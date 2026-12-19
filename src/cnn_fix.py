"""Experiment "Perbaikan CNN": why the CNN potential map misses big floods the logistic regression catches, and
whether a fix helps.

    python -m src.cnn_fix --check          # step 0: re-score the main model on the 7 tests (must equal the website)
    python -m src.cnn_fix --diagnose       # step 1: CNN-missed cells, features, training range, tile edges, figures
    python -m src.cnn_fix --select         # step 2: choose L2 / lambda by spatial CV inside Demak wave 1 (seed 42)
    python -m src.cnn_fix --train          # step 2: train the chosen settings, 3 seeds (42, 0, 1), on Demak wave 1
    python -m src.cnn_fix --evaluate       # step 3: every version on the 7 tests -> results.json + tables

Everything is written under outputs/susceptibility_experiments/cnn_fix/. The main model
(outputs/susceptibility_model/) is only read. All new models are trained on Demak wave 1 only, terrain only,
with the main model's standardization, the same small U-Net and the same training recipe
(src.susceptibility.train_model), and their settings are chosen only from Demak wave-1 validation.

Versions:
  a  overlap   main CNN, 50%-overlap sliding window with centre-weighted averaging (no retraining)
  b  residual  logit = frozen main-model logistic regression + CNN correction (output layer starts at zero,
               so the model starts exactly at the logistic regression), L2 on the correction
  c  max rank  max(rank CNN, rank LR) of the main model (no retraining)
  d  augment   plain CNN retrained with extra random scale/shift (+-10%) of elevation and distance to river
  e  distil    plain CNN retrained with loss = BCE + lambda * MSE(CNN logit, frozen LR logit)
  b/d/e also as a 50/50 rank ensemble with the main logistic regression.
"""

from __future__ import annotations

import argparse
import json
import time
from pathlib import Path

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from scipy import ndimage

from src.predict import tile_offsets, _pad_to_tile
from src.susceptibility import (FACTOR, PATCH, LogReg, _augment, average_precision, build, capture, fold_masks,
                                load_saved_model, percentile_rank, prepare_features, rank_ensemble, roc_auc,
                                small_unet, standardize, MODEL_DIR, N_FOLDS)

REPO = Path(__file__).resolve().parents[1]
OUT = REPO / "outputs" / "susceptibility_experiments" / "cnn_fix"
SEEDS = (42, 0, 1)
SELECT_SEED = 42
L2_GRID = (0.01, 0.1, 1.0)
LAMBDA_GRID = (0.1, 0.5, 1.0)
JITTER = 0.10                                   # d) random scale and shift of elevation / distance to river
JITTER_FEATURES = ("elev", "dist_river_km")
CELL_KM2 = 0.03 * 0.03
# the 7 tests: (region, label, score without cropland cells); the mean is over the first 6
TESTS = [("demak_2024", "Demak w2 28 Mar", False), ("demak_2024_16mar", "Demak 16 Mar", False),
         ("cirebon", "Cirebon Jan 2025", False), ("cirebon_2025_12", "Cirebon Des 2025", False),
         ("karawang", "Karawang", False), ("pekalongan", "Pekalongan", False),
         ("indramayu", "Indramayu (tanpa cropland)", True)]
MEAN_OVER = 6
CROPLAND, CROP_SHARE = "wc_40", 0.5


# --------------------------------------------------------------------------- models


class ResidualNet(nn.Module):
    """logit = frozen logistic regression + CNN correction. The CNN's output layer starts at zero, so an
    untrained ResidualNet gives exactly the logistic regression's logit."""

    def __init__(self, logreg: LogReg, n_features: int):
        super().__init__()
        self.lin = logreg
        for p in self.lin.parameters():
            p.requires_grad_(False)
        self.cnn = small_unet(n_features)
        head = self.cnn.segmentation_head[0]
        nn.init.zeros_(head.weight)
        nn.init.zeros_(head.bias)

    def correction(self, x):
        return self.cnn(x)

    def forward(self, x):
        return self.lin(x) + self.cnn(x)


def logreg_from(model: LogReg) -> LogReg:
    """A frozen copy of a logistic regression (so training never touches the original)."""
    n = model.lin.in_channels
    out = LogReg(n)
    out.load_state_dict({k: v.detach().clone() for k, v in model.state_dict().items()})
    for p in out.parameters():
        p.requires_grad_(False)
    return out.eval()


def jitter(xb: torch.Tensor, idx: list[int], mean: np.ndarray, std: np.ndarray, gen: torch.Generator,
           amount: float = JITTER) -> torch.Tensor:
    """Scale raw feature values by U(1-a, 1+a) and shift them by U(-a, a) standard deviations, per patch, on
    standardized inputs: raw' = raw * s + b * std  ->  x' = x * s + (mean * (s - 1)) / std + b."""
    xb = xb.clone()
    for i in idx:
        s = 1.0 + amount * (2 * torch.rand(1, generator=gen).item() - 1)
        b = amount * (2 * torch.rand(1, generator=gen).item() - 1)
        xb[i] = xb[i] * s + float(mean[i] * (s - 1.0) / std[i]) + b
    return xb


def train_variant(mode: str, x: np.ndarray, y: np.ndarray, device: torch.device, seed: int,
                  logreg: LogReg | None = None, l2: float = 0.0, lam: float = 0.0, jitter_idx=None,
                  mean=None, std=None, epochs: int = 30, steps: int = 40, batch: int = 16, lr: float = 1e-3,
                  patch: int = PATCH) -> nn.Module:
    """src.susceptibility.train_model with the same patches, augmentation, optimizer and schedule, plus:
    mode 'plain' (the main recipe), 'residual' (needs logreg, l2), 'distil' (needs logreg, lam),
    'augment' (needs jitter_idx, mean, std)."""
    torch.manual_seed(seed)
    rng = np.random.default_rng(seed)
    gen = torch.Generator().manual_seed(seed + 1)
    if mode == "residual":
        model = ResidualNet(logreg_from(logreg), x.shape[0]).to(device)
    else:
        model = build("cnn", x.shape[0]).to(device)
    teacher = logreg_from(logreg).to(device) if mode == "distil" else None
    pos, neg = int((y == 1).sum()), int((y == 0).sum())
    pos_weight = torch.tensor(min(10.0, neg / max(pos, 1)), device=device)
    params = [p for p in model.parameters() if p.requires_grad]
    opt = torch.optim.AdamW(params, lr=lr, weight_decay=1e-4)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, epochs * steps)
    xt, yt = torch.from_numpy(x), torch.from_numpy(y.astype(np.float32))
    h, w = y.shape
    patch = min(patch, h, w)
    frac = ndimage.uniform_filter((y >= 0).astype(np.float32), size=patch, mode="constant")
    half = patch // 2
    rr, cc = np.meshgrid(np.arange(0, h - patch + 1, 8), np.arange(0, w - patch + 1, 8), indexing="ij")
    f = frac[np.minimum(rr + half, h - 1), np.minimum(cc + half, w - 1)]
    keep = f >= 0.2 if (f >= 0.2).any() else f > 0
    if not keep.any():
        raise ValueError("no labelled cells to train on")
    corners = np.stack([rr[keep], cc[keep]], axis=1)
    model.train()
    if mode == "residual":
        model.lin.eval()
    for _ in range(epochs * steps):
        xs, ys = [], []
        for r, c in corners[rng.integers(0, len(corners), batch)]:
            xb, yb = _augment(xt[:, r:r + patch, c:c + patch], yt[r:r + patch, c:c + patch])
            if mode == "augment":
                xb = jitter(xb, jitter_idx, mean, std, gen)
            xs.append(xb)
            ys.append(yb)
        xb, yb = torch.stack(xs).to(device), torch.stack(ys).to(device)
        m = yb >= 0
        if not m.any():
            continue
        if mode == "residual":
            corr = model.correction(xb)[:, 0]
            logits = model.lin(xb)[:, 0] + corr
            loss = F.binary_cross_entropy_with_logits(logits[m], yb[m], pos_weight=pos_weight) + l2 * (corr[m] ** 2).mean()
        else:
            logits = model(xb)[:, 0]
            loss = F.binary_cross_entropy_with_logits(logits[m], yb[m], pos_weight=pos_weight)
            if mode == "distil":
                with torch.no_grad():
                    t = teacher(xb)[:, 0]
                loss = loss + lam * F.mse_loss(logits[m], t[m])
        opt.zero_grad(set_to_none=True)
        loss.backward()
        opt.step()
        sched.step()
    model.eval()
    return model


# --------------------------------------------------------------------------- prediction


def centre_weights(tile: int, floor: float = 0.05) -> np.ndarray:
    """[tile, tile] weights for stitching: a separable triangle (1 at the centre, `floor` at the edges)."""
    r = 1.0 - np.abs(np.arange(tile) + 0.5 - tile / 2) / (tile / 2)
    r = np.maximum(r, floor)
    return np.outer(r, r).astype(np.float64)


@torch.no_grad()
def predict_weighted(models, x: np.ndarray, device: torch.device, tile: int = 512, overlap: int = 256,
                     batch_size: int = 4) -> np.ndarray:
    """Probability [H, W] from [C, H, W]: sliding window with `overlap` (default 50%), tiles averaged with
    centre-heavy weights, and the seed models averaged. Same size as the input."""
    models = models if isinstance(models, (list, tuple)) else [models]
    shape = x.shape[1:]
    offsets = tile_offsets(shape, tile, overlap)
    padded = _pad_to_tile(x, tile)
    ph, pw = max(shape[0], tile), max(shape[1], tile)
    total, wsum = np.zeros((ph, pw)), np.zeros((ph, pw))
    wt = centre_weights(tile)
    for i in range(0, len(offsets), batch_size):
        offs = offsets[i:i + batch_size]
        xb = torch.from_numpy(np.stack([padded[:, r:r + tile, c:c + tile] for r, c in offs])).to(device)
        p = sum(torch.sigmoid(m(xb).float())[:, 0] for m in models) / len(models)
        for pi, (r, c) in zip(p.cpu().numpy(), offs):
            total[r:r + tile, c:c + tile] += pi * wt
            wsum[r:r + tile, c:c + tile] += wt
    h, w = shape
    return (total[:h, :w] / wsum[:h, :w]).astype(np.float32)


@torch.no_grad()
def predict_plain(models, x: np.ndarray, device: torch.device) -> np.ndarray:
    """The website's prediction (src.susceptibility.predict_susceptibility: tile 512, overlap 128, plain mean)."""
    from src.predict import predict_array
    return predict_array(list(models) if isinstance(models, (list, tuple)) else [models], x, device,
                         tile=512, overlap=128, batch_size=4)


def tile_edge_distance(shape, tile: int = 512, overlap: int = 128) -> np.ndarray:
    """Per cell, the largest distance (cells) to the border of any tile covering it, for the website's tiling:
    small = the cell is only ever seen near a tile edge."""
    h, w = shape
    best = np.zeros((max(h, tile), max(w, tile)), np.int32)
    ii = np.arange(tile)
    d1 = np.minimum(ii, tile - 1 - ii)
    dd = np.minimum(d1[:, None], d1[None, :]).astype(np.int32)
    for r, c in tile_offsets(shape, tile, overlap):
        np.maximum(best[r:r + tile, c:c + tile], dd, out=best[r:r + tile, c:c + tile])
    return best[:h, :w]


# --------------------------------------------------------------------------- scoring


def scores(score: np.ndarray, y: np.ndarray, where: np.ndarray) -> dict:
    sel = where & (y >= 0) & np.isfinite(score)
    p, t = score[sel], y[sel]
    return {"auc": roc_auc(p, t), "top20": capture(p, t, 0.2), "top10": capture(p, t, 0.1),
            "ap": average_precision(p, t), "n_cells": int(t.size), "flooded": int((t == 1).sum())}


def missed_cells(cnn: np.ndarray, lr: np.ndarray, y: np.ndarray, where: np.ndarray) -> tuple[np.ndarray, dict]:
    """'CNN-missed' cells: really flooded, logistic-regression rank in the top 20% but CNN rank below 50%
    (ranks among the scored cells). Also returns the cells both models caught (both in the top 20%)."""
    sel = where & (y >= 0) & np.isfinite(cnn) & np.isfinite(lr)
    rc, rl = percentile_rank(cnn, sel), percentile_rank(lr, sel)
    flooded = sel & (y == 1)
    missed = flooded & (rl > 0.8) & (rc < 0.5)
    both = flooded & (rl > 0.8) & (rc > 0.8)
    return missed, {"flooded": flooded, "both": both, "rank_cnn": rc, "rank_lr": rl, "scored": sel}


def rescued(score: np.ndarray, missed: np.ndarray, scored: np.ndarray, frac: float = 0.2) -> float:
    """Share of the CNN-missed cells that a version puts in its top `frac` (rank among the scored cells)."""
    if not missed.any():
        return float("nan")
    r = percentile_rank(score, scored)
    return float((r[missed] > 1.0 - frac).mean())


# --------------------------------------------------------------------------- data


def load_tests(device, names=None, log=print) -> dict:
    """The 7 test cases (features, valid, labels, cropland), cached as .npz under OUT/cache (the radar model
    runs once per region)."""
    from src.predict import load_runs
    from src.susceptibility_experiments import region_case
    cache = OUT / "cache"
    cache.mkdir(parents=True, exist_ok=True)
    out, e1 = {}, None
    for name, label, no_crop in TESTS:
        if names and name not in names:
            continue
        f = cache / f"{name}.npz"
        if not f.exists():
            if e1 is None:
                e1 = load_runs([REPO / "outputs" / f"e1_unet_s1_s{s}" for s in (42, 0, 1)], device)
            t0 = time.perf_counter()
            c = region_case(name, e1)
            crop = np.nan_to_num(c["terrain"][c["terrain_names"].index(CROPLAND)], nan=0.0) >= CROP_SHARE
            np.savez_compressed(f, features=c["features"], valid=c["valid"], y=c["labels"]["flood"], crop=crop,
                                land=c["land"], names=np.array(c["names"]))
            log(f"{name}: case built in {time.perf_counter() - t0:.0f} s")
        d = np.load(f)
        out[name] = {"label": label, "no_crop": no_crop, "features": d["features"], "valid": d["valid"],
                     "y": d["y"], "crop": d["crop"], "land": d["land"], "names": [str(n) for n in d["names"]]}
        out[name]["where"] = out[name]["valid"] & ~out[name]["crop"] if no_crop else out[name]["valid"]
    return out


def demak_train(bundle: dict):
    """Demak wave 1 inputs of the main model: x (main standardization), y, valid, raw features."""
    from src.susceptibility_experiments import demak_wave1_case
    case = demak_wave1_case()
    x, _ = prepare_features(bundle, case["features"], case["names"], case["valid"])
    y = np.where(case["valid"], case["labels"]["flood"], -1).astype(np.int8)
    idx = [case["names"].index(n) for n in bundle["meta"]["features"]]
    return x, y, case["valid"], case["features"][idx]


# --------------------------------------------------------------------------- steps


def step_check(bundle, tests, device, log=print) -> dict:
    """Main-model scores on the 7 tests, by the website's prediction; compared with outputs/regions/*/web.json."""
    rows = {}
    for name, t in tests.items():
        x, _ = prepare_features(bundle, t["features"], t["names"], t["valid"])
        cnn = predict_plain(bundle["cnn"], x, device)
        lr = predict_plain([bundle["logreg"]], x, device)
        ens = rank_ensemble(cnn, lr, t["valid"])
        r = {k: scores(v, t["y"], t["where"]) for k, v in (("cnn", cnn), ("logreg", lr), ("ensemble", ens))}
        web = json.loads((REPO / "outputs" / "regions" / name / "web.json").read_text(encoding="utf-8"))
        r["web_all_cells"] = {k: round(web["scores"][k]["auc"], 3) for k in ("cnn", "logreg", "ensemble")}
        r["land_only"] = {k: round(scores(v, t["y"], t["where"] & t["land"])["auc"], 3)
                          for k, v in (("cnn", cnn), ("logreg", lr), ("ensemble", ens))}
        rows[name] = r
        log(f"{t['label']:28s} CNN {r['cnn']['auc']:.3f} LR {r['logreg']['auc']:.3f} Ens {r['ensemble']['auc']:.3f} "
            f"| web {r['web_all_cells']} | land only {r['land_only']}")
    return rows


FEATURE_REPORT = ("elev", "slope", "hand", "log_upa", "dist_river_km")


def step_diagnose(bundle, tests, device, log=print) -> dict:
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    out_dir = OUT / "diagnosis"
    out_dir.mkdir(parents=True, exist_ok=True)
    x_tr, y_tr, v_tr, raw_tr = demak_train(bundle)
    names = bundle["meta"]["features"]
    lo = np.array([np.percentile(raw_tr[i][v_tr], 1) for i in range(len(names))])
    hi = np.array([np.percentile(raw_tr[i][v_tr], 99) for i in range(len(names))])
    res = {}
    for name, t in tests.items():
        x, _ = prepare_features(bundle, t["features"], t["names"], t["valid"])
        cnn = predict_plain(bundle["cnn"], x, device)
        lr = predict_plain([bundle["logreg"]], x, device)
        missed, aux = missed_cells(cnn, lr, t["y"], t["where"])
        flooded, both = aux["flooded"], aux["both"]
        other = flooded & ~missed
        raw = np.stack([t["features"][t["names"].index(n)] for n in names])
        outside = ((raw < lo[:, None, None]) | (raw > hi[:, None, None])).any(axis=0)
        outside_by = {n: float(((raw[i] < lo[i]) | (raw[i] > hi[i]))[missed].mean()) if missed.any() else None
                      for i, n in enumerate(names)}
        edge = tile_edge_distance(t["valid"].shape)
        med = lambda a, m: float(np.median(a[m])) if m.any() else None  # noqa: E731
        mean = lambda a, m: float(np.mean(a[m])) if m.any() else None  # noqa: E731
        feat = {}
        for n in FEATURE_REPORT:
            a = raw[names.index(n)]
            if n == "log_upa":
                a, n = np.expm1(a), "upa_km2"
            feat[n] = {"missed": med(a, missed), "both": med(a, both), "all_flooded": med(a, flooded)}
        for n, lab in (("wc_40", "cropland"), ("wc_50", "built_up"), ("wc_80", "open_water"), ("wc_10", "tree"),
                       ("wc_90", "wetland")):
            a = raw[names.index(n)]
            feat[f"share_{lab}"] = {"missed": mean(a, missed), "both": mean(a, both), "all_flooded": mean(a, flooded)}
        # where the CNN's own score sits: is it low everywhere (a level problem) or only on these cells?
        r = {"label": t["label"], "flooded": int(flooded.sum()), "missed": int(missed.sum()),
             "missed_km2": float(missed.sum() * CELL_KM2), "missed_share": float(missed.sum() / max(1, flooded.sum())),
             "both": int(both.sum()), "features": feat,
             "outside_p1_p99": {"missed": float(outside[missed].mean()) if missed.any() else None,
                                "both": float(outside[both].mean()) if both.any() else None,
                                "other_flooded": float(outside[other].mean()) if other.any() else None,
                                "by_feature_missed": outside_by},
             "tile_edge_cells": {"missed": med(edge, missed), "other_flooded": med(edge, other),
                                 "missed_within_32": float((edge[missed] < 32).mean()) if missed.any() else None,
                                 "other_within_32": float((edge[other] < 32).mean()) if other.any() else None}}
        # beyond the strict definition: flooded cells the CNN ranks only in the middle (50-80%) while the LR puts
        # them in its top 20%, and dry cells the CNN puts in its top 20% while the LR ranks them below 50%
        rc, rl, sc = aux["rank_cnn"], aux["rank_lr"], aux["scored"]
        near = flooded & (rl > 0.8) & (rc >= 0.5) & (rc <= 0.8)
        dry = sc & (t["y"] == 0)
        over = dry & (rc > 0.8) & (rl < 0.5)
        top_c = sc & (rc > 0.8)
        r["ranks_of_flooded"] = {"cnn_median": med(rc, flooded), "lr_median": med(rl, flooded)}
        r["near_missed"] = {"cells": int(near.sum()), "share_of_flooded": float(near.sum() / max(1, flooded.sum()))}
        r["cnn_over_rated_dry"] = {"cells": int(over.sum()), "share_of_cnn_top20": float(over.sum() / max(1, top_c.sum())),
                                   "features": {}}
        for n in FEATURE_REPORT + ("wc_40", "wc_50", "wc_80"):
            a = raw[names.index(n)]
            fn = med if not n.startswith("wc_") else mean
            r["cnn_over_rated_dry"]["features"][n] = {"over_rated": fn(a, over), "flooded": fn(a, flooded)}
        cnn_v = cnn[sc]
        r["cnn_saturation"] = {"share_prob_above_0.99": float((cnn_v > 0.99).mean()),
                               "share_prob_above_0.9": float((cnn_v > 0.9).mean()),
                               "lr_share_above_0.9": float((lr[sc] > 0.9).mean())}
        r["outside_p1_p99"]["near_missed"] = float(outside[near].mean()) if near.any() else None
        r["outside_p1_p99"]["over_rated_dry"] = float(outside[over].mean()) if over.any() else None
        r["outside_p1_p99"]["all_scored"] = float(outside[sc].mean())
        r["tile_edge_cells"]["near_missed"] = med(edge, near)
        res[name] = r
        log(f"{t['label']:28s} near-missed {100 * r['near_missed']['share_of_flooded']:.0f}% of flooded; over-rated dry "
            f"{100 * r['cnn_over_rated_dry']['share_of_cnn_top20']:.0f}% of CNN top 20%; median rank flooded CNN "
            f"{r['ranks_of_flooded']['cnn_median']:.2f} LR {r['ranks_of_flooded']['lr_median']:.2f}; CNN p>0.9 "
            f"{100 * r['cnn_saturation']['share_prob_above_0.9']:.0f}% (LR {100 * r['cnn_saturation']['lr_share_above_0.9']:.0f}%)")
        log(f"{t['label']:28s} missed {r['missed']:,} cells ({r['missed_km2']:.0f} km², {100 * r['missed_share']:.0f}% "
            f"of flooded); outside p1-p99: missed {r['outside_p1_p99']['missed']}, both {r['outside_p1_p99']['both']}; "
            f"tile edge median {r['tile_edge_cells']['missed']} vs {r['tile_edge_cells']['other_flooded']}")
        # figure
        fig, ax = plt.subplots(1, 4, figsize=(16, 4.6))
        yv = np.where(t["where"] & (t["y"] >= 0), t["y"], np.nan).astype(float)
        ax[0].imshow(yv, cmap="Blues", vmin=0, vmax=1, interpolation="nearest")
        ax[0].set_title("Banjir nyata (radar)")
        ax[1].imshow(aux["rank_cnn"], cmap="magma", vmin=0, vmax=1, interpolation="nearest")
        ax[1].set_title("Skor CNN (rank)")
        ax[2].imshow(aux["rank_lr"], cmap="magma", vmin=0, vmax=1, interpolation="nearest")
        ax[2].set_title("Skor RL (rank)")
        base = np.where(t["valid"], 0.85, 1.0)
        rgb = np.dstack([base, base, base])
        rgb[flooded] = (0.55, 0.7, 0.9)
        rgb[missed] = (0.85, 0.1, 0.1)
        ax[3].imshow(rgb, interpolation="nearest")
        ax[3].set_title(f"CNN-meleset (merah): {r['missed_km2']:.0f} km², {100 * r['missed_share']:.0f}%")
        for a in ax:
            a.set_xticks([]), a.set_yticks([])
        fig.suptitle(f"{t['label']}: main model (latih Demak wave 1)")
        fig.tight_layout()
        fig.savefig(out_dir / f"{name}.png", dpi=110)
        plt.close(fig)
    res["_train_ranges_p1_p99"] = {n: [float(lo[i]), float(hi[i])] for i, n in enumerate(names)}
    (out_dir / "diagnosis.json").write_text(json.dumps(res, indent=1), encoding="utf-8")
    return res


def cv_score(mode: str, bundle: dict, device, log=print, **kw) -> dict:
    """Mean held-out wave-1 AUC over the 3 spatial CV folds inside Demak (seed 42). For residual/distil a
    logistic regression trained on the same training folds is the frozen base, so nothing leaks."""
    from src.susceptibility import train_model
    from src.susceptibility_experiments import demak_wave1_case
    case = demak_wave1_case()
    idx = [case["names"].index(n) for n in bundle["meta"]["features"]]
    feats, valid, y1 = case["features"][idx], case["valid"], case["labels"]["flood"]
    aucs, ap = [], []
    for fold in range(N_FOLDS):
        train, test = fold_masks(valid.shape, fold)
        x, mean, std = standardize(feats, valid & train)
        x[:, ~valid] = 0.0
        y_train = np.where(train & valid, y1, -1).astype(np.int8)
        lr = None
        if mode in ("residual", "distil"):
            lr = train_model("logreg", x, y_train, device, SELECT_SEED)
        jidx = [bundle["meta"]["features"].index(n) for n in JITTER_FEATURES]
        model = train_variant(mode, x, y_train, device, SELECT_SEED, logreg=lr, jitter_idx=jidx, mean=mean, std=std, **kw)
        p = predict_plain([model], x, device)
        sel = test & valid & (y1 >= 0)
        aucs.append(roc_auc(p[sel], y1[sel]))
        ap.append(average_precision(p[sel], y1[sel]))
        log(f"  {mode} {kw} fold {fold}: AUC {aucs[-1]:.4f}")
    return {"auc": float(np.mean(aucs)), "auc_folds": aucs, "ap": float(np.mean(ap))}


def step_select(bundle, device, log=print) -> dict:
    sel = {"plain": cv_score("plain", bundle, device, log)}
    for l2 in L2_GRID:
        sel[f"residual_l2={l2}"] = cv_score("residual", bundle, device, log, l2=l2)
    for lam in LAMBDA_GRID:
        sel[f"distil_lambda={lam}"] = cv_score("distil", bundle, device, log, lam=lam)
    sel["augment"] = cv_score("augment", bundle, device, log)
    best_l2 = max(L2_GRID, key=lambda v: sel[f"residual_l2={v}"]["auc"])
    best_lam = max(LAMBDA_GRID, key=lambda v: sel[f"distil_lambda={v}"]["auc"])
    out = {"cv": sel, "chosen": {"residual_l2": best_l2, "distil_lambda": best_lam}, "seed": SELECT_SEED,
           "rule": "highest mean held-out wave-1 AUC over the 3 spatial folds inside Demak (seed 42)"}
    (OUT / "selection.json").write_text(json.dumps(out, indent=1), encoding="utf-8")
    log(f"chosen: {out['chosen']}")
    return out


VERSIONS = {"b_residual": "residual", "d_augment": "augment", "e_distil": "distil"}


def step_train(bundle, device, log=print) -> dict:
    chosen = json.loads((OUT / "selection.json").read_text(encoding="utf-8"))["chosen"]
    x, y, valid, _ = demak_train(bundle)
    mean, std = np.asarray(bundle["meta"]["mean"]), np.asarray(bundle["meta"]["std"])
    jidx = [bundle["meta"]["features"].index(n) for n in JITTER_FEATURES]
    info = {}
    for folder, mode in VERSIONS.items():
        d = OUT / folder
        d.mkdir(parents=True, exist_ok=True)
        kw = {"l2": chosen["residual_l2"]} if mode == "residual" else {"lam": chosen["distil_lambda"]} if mode == "distil" else {}
        secs = []
        for s in SEEDS:
            t0 = time.perf_counter()
            m = train_variant(mode, x, y, device, s, logreg=bundle["logreg"], jitter_idx=jidx, mean=mean, std=std, **kw)
            torch.save(m.state_dict(), d / f"seed{s}.pt")
            secs.append(time.perf_counter() - t0)
            log(f"{folder} seed {s}: {secs[-1]:.0f} s")
        meta = {"mode": mode, "settings": kw, "seeds": list(SEEDS), "train": "Demak wave 1 (terrain only)",
                "standardization": "main model (outputs/susceptibility_model/model.json)", "train_seconds": secs,
                "jitter_features": list(JITTER_FEATURES) if mode == "augment" else None}
        (d / "model.json").write_text(json.dumps(meta, indent=1), encoding="utf-8")
        info[folder] = meta
    return info


def load_version(folder: str, bundle: dict, device) -> list[nn.Module]:
    meta = json.loads((OUT / folder / "model.json").read_text(encoding="utf-8"))
    n = len(bundle["meta"]["features"])
    out = []
    for s in meta["seeds"]:
        m = ResidualNet(bundle["logreg"], n) if meta["mode"] == "residual" else build("cnn", n)
        m.load_state_dict(torch.load(OUT / folder / f"seed{s}.pt", map_location=device, weights_only=True))
        out.append(m.to(device).eval())
    return out


ROWS = ["CNN", "RL", "Ensemble 50/50 (sekarang)", "a overlap", "b residual", "ensemble(b+RL)", "c maks rank",
        "d augmentasi", "ensemble(d+RL)", "e distilasi", "ensemble(e+RL)"]


def step_evaluate(bundle, tests, device, log=print) -> dict:
    versions = {f: load_version(f, bundle, device) for f in VERSIONS if (OUT / f / "model.json").exists()}
    res = {}
    for name, t in tests.items():
        x, _ = prepare_features(bundle, t["features"], t["names"], t["valid"])
        v = t["valid"]
        cnn = predict_plain(bundle["cnn"], x, device)
        lr = predict_plain([bundle["logreg"]], x, device)
        cnn_ov = predict_weighted(bundle["cnn"], x, device)
        maps = {"CNN": cnn, "RL": lr, "Ensemble 50/50 (sekarang)": rank_ensemble(cnn, lr, v), "a overlap": cnn_ov,
                "c maks rank": np.fmax(percentile_rank(cnn, v), percentile_rank(lr, v))}
        res.setdefault("_overlap_used_for_b", None)
        for folder, label, ens in (("b_residual", "b residual", "ensemble(b+RL)"),
                                   ("d_augment", "d augmentasi", "ensemble(d+RL)"),
                                   ("e_distil", "e distilasi", "ensemble(e+RL)")):
            if folder not in versions:
                continue
            p = predict_plain(versions[folder], x, device)
            maps[label] = p
            maps[ens] = rank_ensemble(p, lr, v)
        missed, aux = missed_cells(cnn, lr, t["y"], t["where"])
        r = {}
        for k, m in maps.items():
            r[k] = scores(m, t["y"], t["where"])
            r[k]["rescued_top20"] = rescued(m, missed, aux["scored"])
        # b with the overlap prediction too (used if a) helps)
        if "b_residual" in versions:
            p = predict_weighted(versions["b_residual"], x, device)
            r["b residual (overlap)"] = {**scores(p, t["y"], t["where"]), "rescued_top20": rescued(p, missed, aux["scored"])}
            e = rank_ensemble(p, lr, v)
            r["ensemble(b+RL) (overlap)"] = {**scores(e, t["y"], t["where"]), "rescued_top20": rescued(e, missed, aux["scored"])}
        r["_missed_cells"] = int(missed.sum())
        res[name] = {"label": t["label"], "rows": r}
        log(f"{t['label']:28s} " + "  ".join(f"{k}: {r[k]['auc']:.3f}" for k in maps))
    res.pop("_overlap_used_for_b", None)
    out = {"tests": res, "mean_over": [n for n, _, _ in TESTS[:MEAN_OVER]]}
    out["summary"] = summarize(out)
    (OUT / "results.json").write_text(json.dumps(out, indent=1), encoding="utf-8")
    return out


def summarize(out: dict) -> dict:
    names = [n for n in out["mean_over"] if n in out["tests"]]
    rows = [k for k in out["tests"][names[0]]["rows"] if not k.startswith("_")]
    summ = {}
    for k in rows:
        s = {}
        for metric in ("auc", "top20", "top10", "ap", "rescued_top20"):
            vals = [out["tests"][n]["rows"][k][metric] for n in names]
            s[metric] = {"mean": float(np.nanmean(vals)), "min": float(np.nanmin(vals))}
        summ[k] = s
    return summ


def decide(out: dict, overlap_helps: bool) -> dict:
    """The fixed decision rule: candidate = highest mean AUC (6 tests); it replaces the main model only if
    mean AUC >= Ensemble 50/50 + 0.01, no test drops by more than 0.02, and mean top 20% does not drop."""
    ref = "Ensemble 50/50 (sekarang)"
    names = [n for n in out["mean_over"] if n in out["tests"]]
    summ = out["summary"]
    cands = [k for k in summ if k != ref]
    if not overlap_helps:
        cands = [k for k in cands if "(overlap)" not in k]
    else:
        cands = [k for k in cands if k not in ("b residual", "ensemble(b+RL)")]
    best = max(cands, key=lambda k: summ[k]["auc"]["mean"])
    gain = summ[best]["auc"]["mean"] - summ[ref]["auc"]["mean"]
    drops = {n: out["tests"][n]["rows"][best]["auc"] - out["tests"][n]["rows"][ref]["auc"] for n in names}
    top20 = summ[best]["top20"]["mean"] - summ[ref]["top20"]["mean"]
    ok = gain >= 0.01 and min(drops.values()) >= -0.02 and top20 >= 0
    return {"candidate": best, "mean_auc_gain": gain, "worst_test_change": min(drops.values()), "per_test_change": drops,
            "mean_top20_change": top20, "replace": bool(ok), "overlap_helps": overlap_helps}


def markdown_tables(out: dict) -> str:
    names = [n for n, _, _ in TESTS if n in out["tests"]]
    rows = [k for k in out["tests"][names[0]]["rows"] if not k.startswith("_")]
    md = []
    for metric, title in (("auc", "AUC"), ("top20", "Top 20%"), ("top10", "Top 10%"), ("ap", "AP"),
                          ("rescued_top20", "% sel CNN-meleset yang masuk top 20%")):
        head = "| Versi | " + " | ".join(out["tests"][n]["label"] for n in names) + " | Rata-rata (6) | Min (6) |"
        md += [f"**{title}**", "", head, "|" + "---|" * (len(names) + 3)]
        for k in rows:
            vals = [out["tests"][n]["rows"][k][metric] for n in names]
            s = out["summary"][k][metric]
            md.append(f"| {k} | " + " | ".join("–" if v is None or v != v else f"{v:.3f}" for v in vals) +
                      f" | {s['mean']:.3f} | {s['min']:.3f} |")
        md.append("")
    return "\n".join(md)


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    for f in ("check", "diagnose", "select", "train", "evaluate"):
        ap.add_argument(f"--{f}", action="store_true")
    ap.add_argument("--device", default=None)
    args = ap.parse_args()
    device = torch.device(args.device or ("cuda" if torch.cuda.is_available() else "cpu"))
    OUT.mkdir(parents=True, exist_ok=True)
    bundle = load_saved_model(MODEL_DIR, device)
    need_tests = args.check or args.diagnose or args.evaluate
    tests = load_tests(device) if need_tests else None
    if args.check:
        r = step_check(bundle, tests, device)
        (OUT / "check.json").write_text(json.dumps(r, indent=1), encoding="utf-8")
    if args.diagnose:
        step_diagnose(bundle, tests, device)
    if args.select:
        step_select(bundle, device)
    if args.train:
        step_train(bundle, device)
    if args.evaluate:
        out = step_evaluate(bundle, tests, device)
        s = out["summary"]
        overlap_helps = s["a overlap"]["auc"]["mean"] > s["CNN"]["auc"]["mean"]
        out["decision"] = decide(out, overlap_helps)
        (OUT / "results.json").write_text(json.dumps(out, indent=1), encoding="utf-8")
        (OUT / "tables.md").write_text(markdown_tables(out), encoding="utf-8")
        print(json.dumps(out["decision"], indent=1))


if __name__ == "__main__":
    main()
