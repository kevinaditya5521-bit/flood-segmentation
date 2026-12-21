"""Flood susceptibility for the Demak case study: predict WHERE floods happen from the landscape.

    python -m src.susceptibility                 # full run (3-fold spatial CV, 3 CNN seeds), ~10 min on a GPU
    python -m src.susceptibility --quick         # smoke run, ~1 min

The flood maps in Phase 7 say where water WAS. This module learns, from static features
that exist before any flood (terrain, drainage, land cover, water history: src.gee.terrain),
which places tend to flood, and tests that as a prediction:

* **Labels** come from the radar model's maps: a 30 m cell is "flooded" in a wave when at
  least half of its 3x3 10 m pixels are new water (water on the flood date(s), dry on
  28 Jan, not JRC permanent water). Cells that were already water are ignored.
* **Train on wave 1 only** (8 Feb breach), then score how well the map predicts where
  **wave 2** (17 Mar breach, plus the rain before it) flooded: a different event five weeks later.
* **Spatial cross-validation**: the box is cut into 6x6 blocks in 3 diagonal folds. Each
  model is trained on two folds (minus a buffer around the test blocks, so neighbouring
  pixels can't leak) and scored on the third.
* **Models**: logistic regression on the per-cell features (baseline) and a small U-Net
  that also sees each cell's surroundings (the deep learning model). Each is also trained
  without the JRC water-history feature, to show what terrain alone predicts.

Metrics: ROC AUC, average precision, and "capture": the share of flooded cells that fall in
the 20% of land the model rates most susceptible (a random map captures 20%).
"""

from __future__ import annotations

import argparse
import json
import time
from pathlib import Path

import numpy as np
import pandas as pd
import rasterio
import torch
import torch.nn as nn
import torch.nn.functional as F
from scipy import ndimage

from src.predict import MASK_NODATA, predict_array, write_mask

REPO = Path(__file__).resolve().parents[1]
EVENT = "demak_2024"
FACTOR = 3                    # 30 m feature cells / 10 m mask pixels
FLOOD_SHARE = 0.5             # a cell is flooded if >= half its 10 m pixels are new water
RIVER_UPA_KM2 = 25.0          # MERIT upstream area that counts as a river for distance-to-river
N_BLOCKS, N_FOLDS = 6, 3
BUFFER = 16                   # cells (480 m) dropped from training around test blocks
PATCH = 64
CAPTURE_FRAC = 0.2
HISTORY_FEATURES = ("occurrence",)
WAVES = {"wave1": ["during"], "wave2": ["before2", "during2"]}   # flood dates per wave; baseline = "before"


# --------------------------------------------------------------------------- features and labels


def load_terrain(path) -> tuple[np.ndarray, list[str], dict]:
    with rasterio.open(path) as src:
        arr = src.read().astype(np.float32)
        names = list(src.descriptions)
        profile = src.profile.copy()
    if any(n is None for n in names):
        from src.gee.terrain import TERRAIN_BANDS
        names = list(TERRAIN_BANDS)
    return arr, names, profile


def derive_features(raw: np.ndarray, names: list[str], cell_m: float = 30.0,
                    river_upa_km2: float = RIVER_UPA_KM2) -> tuple[np.ndarray, list[str], np.ndarray]:
    """Model features [F, H, W], their names, and a valid-cell mask.

    MERIT Hydro is undefined over the sea (-inf); those cells get HAND 0 / no drainage and
    stay valid as long as the DEM is defined. Distance to river is computed here from upa.
    """
    b = {n: raw[i] for i, n in enumerate(names)}
    valid = np.isfinite(b["elev"]) & np.isfinite(b["slope"])
    fin = lambda x, fill=0.0: np.where(np.isfinite(x), x, fill).astype(np.float32)  # noqa: E731
    upa = fin(b["upa"])
    river = upa >= river_upa_km2
    dist = ndimage.distance_transform_edt(~river) * cell_m / 1000.0 if river.any() else np.zeros_like(upa)
    feats = {
        "elev": fin(b["elev"]), "slope": fin(b["slope"]), "hand": np.clip(fin(b["hand"]), 0, 100),
        "log_upa": np.log1p(np.clip(upa, 0, None)), "dist_river_km": dist.astype(np.float32),
        "occurrence": fin(b["occurrence"]) / 100.0,
    }
    feats.update({n: fin(b[n]) for n in names if n.startswith("wc_")})
    return np.stack(list(feats.values())), list(feats), valid


def coarsen(x: np.ndarray, factor: int = FACTOR) -> np.ndarray:
    """Mean over factor x factor blocks ([H, W] -> [H/f, W/f]); H and W must divide by f."""
    h, w = x.shape
    if h % factor or w % factor:
        raise ValueError(f"shape {x.shape} is not divisible by {factor}")
    return x.reshape(h // factor, factor, w // factor, factor).mean(axis=(1, 3))


def flood_labels(before: np.ndarray, floods: list[np.ndarray], permanent: np.ndarray | None = None,
                 factor: int = FACTOR, share: float = FLOOD_SHARE) -> np.ndarray:
    """30 m labels from 10 m masks: 1 flooded, 0 not, -1 ignore (already water, or no data)."""
    valid = before != MASK_NODATA
    water = np.zeros(before.shape, bool)
    for m in floods:
        valid &= m != MASK_NODATA
        water |= m == 1
    already = before == 1
    if permanent is not None:
        already |= permanent == 1
    new = water & ~already & valid
    n_valid = coarsen(valid.astype(np.float32), factor)
    new_share = coarsen(new.astype(np.float32), factor) / np.maximum(n_valid, 1e-6)
    already_share = coarsen((already & valid).astype(np.float32), factor) / np.maximum(n_valid, 1e-6)
    y = (new_share >= share).astype(np.int8)
    y[(already_share >= 0.5) | (n_valid < 0.5)] = -1
    return y


def fold_masks(shape, fold: int, n_blocks: int = N_BLOCKS, n_folds: int = N_FOLDS,
               buffer: int = BUFFER) -> tuple[np.ndarray, np.ndarray]:
    """(train, test) cell masks for one spatial fold: blocks with (i + j) % n_folds == fold are test;
    training drops `buffer` cells around them."""
    h, w = shape
    bi = np.minimum(np.arange(h) * n_blocks // h, n_blocks - 1)
    bj = np.minimum(np.arange(w) * n_blocks // w, n_blocks - 1)
    test = ((bi[:, None] + bj[None, :]) % n_folds) == fold
    near = ndimage.binary_dilation(test, iterations=buffer) if buffer else test
    return ~near, test


# --------------------------------------------------------------------------- metrics


def roc_auc(score: np.ndarray, y: np.ndarray) -> float:
    """Mann-Whitney AUC with tie handling; NaN unless both classes are present."""
    score, y = np.asarray(score, np.float64).ravel(), np.asarray(y).ravel()
    pos, neg = int((y == 1).sum()), int((y == 0).sum())
    if not pos or not neg:
        return float("nan")
    ranks = pd.Series(score).rank(method="average").to_numpy()
    return float((ranks[y == 1].sum() - pos * (pos + 1) / 2) / (pos * neg))


def average_precision(score: np.ndarray, y: np.ndarray) -> float:
    score, y = np.asarray(score, np.float64).ravel(), np.asarray(y).ravel()
    pos = int((y == 1).sum())
    if not pos:
        return float("nan")
    order = np.argsort(-score, kind="stable")
    hits = (y[order] == 1).astype(np.float64)
    precision = np.cumsum(hits) / np.arange(1, len(hits) + 1)
    return float((precision * hits).sum() / pos)


def capture(score: np.ndarray, y: np.ndarray, frac: float = CAPTURE_FRAC) -> float:
    """Share of flooded cells inside the top `frac` of cells by score."""
    score, y = np.asarray(score).ravel(), np.asarray(y).ravel()
    pos = int((y == 1).sum())
    if not pos:
        return float("nan")
    k = max(1, int(round(frac * len(score))))
    top = np.argsort(-score, kind="stable")[:k]
    return float((y[top] == 1).sum() / pos)


def score_map(prob: np.ndarray, y: np.ndarray, where: np.ndarray) -> dict:
    sel = where & (y >= 0) & np.isfinite(prob)
    p, t = prob[sel], y[sel]
    return {"auc": roc_auc(p, t), "ap": average_precision(p, t), "capture20": capture(p, t),
            "base_rate": float((t == 1).mean()) if t.size else float("nan"), "n_cells": int(t.size)}


# --------------------------------------------------------------------------- models


class LogReg(nn.Module):
    """Per-cell logistic regression, written as a 1x1 convolution so it shares the CNN's code path."""

    def __init__(self, n_features: int):
        super().__init__()
        self.lin = nn.Conv2d(n_features, 1, kernel_size=1)

    def forward(self, x):
        return self.lin(x)


def small_unet(n_features: int) -> nn.Module:
    import segmentation_models_pytorch as smp
    return smp.Unet("resnet18", encoder_weights=None, in_channels=n_features, classes=1,
                    encoder_depth=4, decoder_channels=(128, 64, 32, 16))


def build(kind: str, n_features: int) -> nn.Module:
    return {"logreg": LogReg, "cnn": small_unet}[kind](n_features)


def standardize(x: np.ndarray, where: np.ndarray) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    mean = np.array([c[where].mean() for c in x], np.float32)
    std = np.array([c[where].std() for c in x], np.float32)
    std[std < 1e-6] = 1.0
    return ((x - mean[:, None, None]) / std[:, None, None]).astype(np.float32), mean, std


def _augment(x: torch.Tensor, y: torch.Tensor):
    k = int(torch.randint(4, (1,)))
    x, y = torch.rot90(x, k, (-2, -1)), torch.rot90(y, k, (-2, -1))
    if torch.rand(1) < 0.5:
        x, y = torch.flip(x, (-1,)), torch.flip(y, (-1,))
    return x, y


def train_model(kind: str, x: np.ndarray, y: np.ndarray, device: torch.device, seed: int = 0,
                epochs: int = 30, steps: int = 40, batch: int = 16, lr: float | None = None, patch: int = PATCH,
                on_epoch=None) -> nn.Module:
    """Train on random patches of `x` [F, H, W]; `y` [H, W] in {-1, 0, 1} (-1 = not trained on).

    Default learning rate: 1e-3 for the CNN, 3e-2 for the (convex, 16-weight) logistic regression.
    `on_epoch(done, epochs)`, if given, is called after each epoch (progress only; training is unchanged).
    """
    lr = lr if lr is not None else (3e-2 if kind == "logreg" else 1e-3)
    torch.manual_seed(seed)
    rng = np.random.default_rng(seed)
    model = build(kind, x.shape[0]).to(device)
    pos, neg = int((y == 1).sum()), int((y == 0).sum())
    pos_weight = torch.tensor(min(10.0, neg / max(pos, 1)), device=device)
    opt = torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=1e-4)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, epochs * steps)
    xt, yt = torch.from_numpy(x), torch.from_numpy(y.astype(np.float32))
    h, w = y.shape
    patch = min(patch, h, w)
    # candidate patch corners on a stride-8 lattice, kept if >= 20% of the patch is labelled
    # (or, for tiny training areas, any labelled pixel at all)
    frac = ndimage.uniform_filter((y >= 0).astype(np.float32), size=patch, mode="constant")
    half = patch // 2
    rr, cc = np.meshgrid(np.arange(0, h - patch + 1, 8), np.arange(0, w - patch + 1, 8), indexing="ij")
    f = frac[np.minimum(rr + half, h - 1), np.minimum(cc + half, w - 1)]
    keep = f >= 0.2 if (f >= 0.2).any() else f > 0
    if not keep.any():
        raise ValueError("no labelled cells to train on")
    corners = np.stack([rr[keep], cc[keep]], axis=1)
    model.train()
    for step in range(epochs * steps):
        xs, ys = [], []
        for r, c in corners[rng.integers(0, len(corners), batch)]:
            xb, yb = _augment(xt[:, r:r + patch, c:c + patch], yt[r:r + patch, c:c + patch])
            xs.append(xb)
            ys.append(yb)
        xb, yb = torch.stack(xs).to(device), torch.stack(ys).to(device)
        logits = model(xb)[:, 0]
        m = yb >= 0
        if not m.any():
            continue
        loss = F.binary_cross_entropy_with_logits(logits[m], yb[m], pos_weight=pos_weight)
        opt.zero_grad(set_to_none=True)
        loss.backward()
        opt.step()
        sched.step()
        if on_epoch is not None and (step + 1) % steps == 0:
            on_epoch((step + 1) // steps, epochs)
    model.eval()
    return model


def predict(model: nn.Module, x: np.ndarray, device: torch.device) -> np.ndarray:
    return predict_array([model], x, device, tile=512, overlap=128, batch_size=4)


# --------------------------------------------------------------------------- experiment


def event_waves(ev: dict) -> dict[str, list[str]]:
    """Flood dates per wave from the event config: `susceptibility_waves`, else the `changes` targets."""
    if ev.get("susceptibility_waves"):
        return {k: list(v) for k, v in ev["susceptibility_waves"].items()}
    return {k: [b] for k, (_, b) in (ev.get("changes") or {}).items()}


def load_case(terrain_path, masks_dir, permanent_path, event: str = EVENT, waves: dict | None = None,
              baseline: str = "before") -> dict:
    raw, names, profile = load_terrain(terrain_path)
    feats, feat_names, valid = derive_features(raw, names)
    read = lambda p: rasterio.open(p).read(1)  # noqa: E731
    mask = lambda ph: read(Path(masks_dir) / f"{event}_{ph}_e1_s1_mask.tif")  # noqa: E731
    perm = read(permanent_path) if permanent_path and Path(permanent_path).exists() else None
    before = mask(baseline)
    labels = {wave: flood_labels(before, [mask(p) for p in phases], perm) for wave, phases in (waves or WAVES).items()}
    for y in labels.values():
        if y.shape != valid.shape:
            raise ValueError(f"labels {y.shape} and features {valid.shape} are not on the same grid")
        y[~valid] = -1
    return {"features": feats, "names": feat_names, "valid": valid, "labels": labels, "profile": profile,
            "event": event}


def event_case(event: str) -> dict:
    """load_case with the standard paths and the event's config (waves, baseline)."""
    from src.gee.export_indonesia import get_event
    ev = get_event(event)
    d = REPO / "data" / "indonesia" / event
    return load_case(d / f"{event}_terrain30m.tif", REPO / "outputs" / event, d / f"{event}_jrc.tif", event,
                     event_waves(ev), ev.get("baseline", "before"))


def transfer(train: dict, test: dict, out_dir: Path, train_wave: str = "wave1", seeds=(0, 1, 2),
             epochs: int = 30, steps: int = 40, device: torch.device | None = None, log=print) -> dict:
    """Train on one event's flooding, predict another event's: does susceptibility carry to a new place?

    The test event's features are standardized with the TRAINING event's statistics (it is
    unseen data), and every test cell with a label is scored. Writes the test event's maps.
    """
    device = device or torch.device("cuda" if torch.cuda.is_available() else "cpu")
    if train["names"] != test["names"]:
        raise ValueError("the two events have different feature sets")
    names, y_tr = train["names"], train["labels"][train_wave]
    variants = {"all": list(range(len(names))),
                "terrain_only": [i for i, n in enumerate(names) if n not in HISTORY_FEATURES]}
    rows, out_dir = [], Path(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    for variant, idx in variants.items():
        x_tr, mean, std = standardize(train["features"][idx], train["valid"])
        x_tr[:, ~train["valid"]] = 0.0
        x_te = ((test["features"][idx] - mean[:, None, None]) / std[:, None, None]).astype(np.float32)
        x_te[:, ~test["valid"]] = 0.0
        for kind in ("logreg", "cnn"):
            probs = []
            for seed in (seeds if kind == "cnn" else seeds[:1]):
                model = train_model(kind, x_tr, np.where(train["valid"], y_tr, -1).astype(np.int8), device, seed,
                                    epochs, steps)
                prob = predict(model, x_te, device)
                probs.append(prob)
                for wave, y in test["labels"].items():
                    r = {"variant": variant, "model": kind, "seed": seed, "test_wave": wave,
                         **score_map(prob, y, test["valid"])}
                    rows.append(r)
                    log(f"{variant:12s} {kind:6s} seed {seed} -> {test['event']} {wave}: AUC {r['auc']:.3f}, "
                        f"capture20 {r['capture20']:.2f}")
            if variant == "all":   # save the seed-averaged map of the full-feature model
                m = np.mean(probs, axis=0).astype(np.float32)
                m[~test["valid"]] = np.nan
                write_mask(out_dir / f"{test['event']}_susceptibility_{kind}.tif", m,
                           test["profile"] | {"width": m.shape[1], "height": m.shape[0]}, dtype="float32", nodata=np.nan)
    df = pd.DataFrame(rows)
    df.to_csv(out_dir / "transfer_results.csv", index=False)
    cols = ["auc", "ap", "capture20", "base_rate"]
    res = {}
    for (variant, kind, wave), g in df.groupby(["variant", "model", "test_wave"], sort=False):
        res.setdefault(variant, {}).setdefault(kind, {})[wave] = {
            c: {"mean": float(g[c].mean()), "std": float(g[c].std(ddof=0))} for c in cols}
    summary = {"train_event": train.get("event"), "train_wave": train_wave, "test_event": test["event"],
               "results": res, "seeds_cnn": list(seeds), "epochs": epochs, "steps_per_epoch": steps,
               "label_counts": {w: {"flooded": int((y == 1).sum()), "dry": int((y == 0).sum())}
                                for w, y in test["labels"].items()}}
    (out_dir / "transfer_metrics.json").write_text(json.dumps(summary, indent=1), encoding="utf-8")
    return summary


def run(case: dict, out_dir: Path, seeds=(0, 1, 2), epochs: int = 30, steps: int = 40, folds=None,
        device: torch.device | None = None, log=print, buffer: int = BUFFER) -> dict:
    device = device or torch.device("cuda" if torch.cuda.is_available() else "cpu")
    feats, names, valid, labels = case["features"], case["names"], case["valid"], case["labels"]
    y1, y2 = labels["wave1"], labels["wave2"]
    variants = {"all": list(range(len(names))),
                "terrain_only": [i for i, n in enumerate(names) if n not in HISTORY_FEATURES]}
    folds = list(range(N_FOLDS)) if folds is None else list(folds)
    rows = []
    for variant, idx in variants.items():
        for fold in folds:
            train, test = fold_masks(valid.shape, fold, buffer=buffer)
            x, _, _ = standardize(feats[idx], valid & train)
            x[:, ~valid] = 0.0
            y_train = np.where(train, y1, -1).astype(np.int8)
            for kind in ("logreg", "cnn"):
                for seed in (seeds if kind == "cnn" else seeds[:1]):
                    t0 = time.perf_counter()
                    model = train_model(kind, x, y_train, device, seed, epochs, steps)
                    prob = predict(model, x, device)
                    res = {"variant": variant, "model": kind, "fold": fold, "seed": seed,
                           "train_s": time.perf_counter() - t0}
                    for name, (y, where) in {"wave1_heldout": (y1, test), "wave2_heldout": (y2, test),
                                             "wave2_all": (y2, valid)}.items():
                        res.update({f"{name}_{k}": v for k, v in score_map(prob, y, where).items()})
                    rows.append(res)
                    log(f"{variant:12s} {kind:6s} fold {fold} seed {seed}: wave1 AUC {res['wave1_heldout_auc']:.3f}, "
                        f"wave2 AUC {res['wave2_heldout_auc']:.3f}, capture20 {res['wave2_heldout_capture20']:.2f} "
                        f"({res['train_s']:.0f} s)")
    cv = pd.DataFrame(rows)
    out_dir.mkdir(parents=True, exist_ok=True)
    cv.to_csv(out_dir / "cv_results.csv", index=False)

    # one map per model, trained on all of wave 1 (the CV numbers above are the honest scores)
    x_all, mean, std = standardize(feats, valid)
    x_all[:, ~valid] = 0.0
    y_all = np.where(valid, y1, -1).astype(np.int8)
    maps = {}
    for kind in ("logreg", "cnn"):
        model = train_model(kind, x_all, y_all, device, seeds[0], epochs, steps)
        prob = predict(model, x_all, device).astype(np.float32)
        prob[~valid] = np.nan
        path = out_dir / f"{EVENT}_susceptibility_{kind}.tif"
        write_mask(path, prob, case["profile"] | {"width": prob.shape[1], "height": prob.shape[0]},
                   dtype="float32", nodata=np.nan)
        maps[kind] = str(path.relative_to(REPO)) if path.is_relative_to(REPO) else str(path)
        if kind == "logreg":
            w = model.lin.weight.detach().cpu().numpy().ravel()
            pd.DataFrame({"feature": names, "coef_per_std": w, "mean": mean, "std": std}) \
                .sort_values("coef_per_std", key=np.abs, ascending=False) \
                .to_csv(out_dir / "logreg_coefficients.csv", index=False)
        # how well the all-wave-1 map matches wave 2 everywhere (temporal check only, no spatial hold-out)
        maps[f"{kind}_wave2_all"] = score_map(np.where(valid, prob, np.nan), y2, valid)

    summary = summarize(cv)
    summary.update({"maps": maps, "features": names, "label_rule": {
        "flood_share": FLOOD_SHARE, "factor": FACTOR, "waves": WAVES, "baseline": "before"},
        "cv": {"n_blocks": N_BLOCKS, "n_folds": len(folds), "buffer_cells": buffer, "seeds_cnn": list(seeds),
               "epochs": epochs, "steps_per_epoch": steps},
        "label_counts": {w: {"flooded": int((y == 1).sum()), "dry": int((y == 0).sum()), "ignored": int((y < 0).sum())}
                         for w, y in labels.items()}})
    (out_dir / "metrics.json").write_text(json.dumps(summary, indent=1), encoding="utf-8")
    return summary


def summarize(cv: pd.DataFrame) -> dict:
    """Mean +- std over folds (and seeds) per variant and model."""
    cols = [c for c in cv.columns if c.endswith(("_auc", "_ap", "_capture20", "_base_rate"))]
    out = {}
    for (variant, kind), g in cv.groupby(["variant", "model"], sort=False):
        # average seeds within a fold first, so std reflects folds
        per_fold = g.groupby("fold")[cols].mean()
        out.setdefault(variant, {})[kind] = {c: {"mean": float(per_fold[c].mean()), "std": float(per_fold[c].std(ddof=0))}
                                             for c in cols}
    return {"results": out}


# --------------------------------------------------------------------------- saved model (predict anywhere, no labels)

MODEL_DIR = REPO / "outputs" / "susceptibility_model"
MODEL_VERSION = 1
# Ensemble = rank average of the CNN (seed mean) and the logistic regression. 50/50 won the rank-ensemble
# test (Dec 2026) on six areas: highest mean AUC (0.851 vs 0.839 for 70/30) and never more than 0.014 below
# the better single model. Change the weight here.
ENSEMBLE_CNN_WEIGHT = 0.5
# Which potential map the website treats as the main model (headline cards, slider, panel cards):
# "ensemble", "cnn" or "logreg". The one place to change it.
MAIN_MAP = "ensemble"
CLIP_FEATURES = ("elev", "slope")   # clipped to the training range before prediction (no extrapolation)


def variant_names(names: list[str], variant: str) -> list[str]:
    """Feature names of a variant: 'all', or 'terrain_only' (without the water-history features)."""
    if variant == "all":
        return list(names)
    if variant == "terrain_only":
        return [n for n in names if n not in HISTORY_FEATURES]
    raise ValueError(f"unknown variant {variant!r}; use 'all' or 'terrain_only'")


def train_saved_model(case: dict, out_dir, variant: str = "terrain_only", seeds=(0, 1, 2), epochs: int = 30,
                      steps: int = 40, wave: str = "wave1", device: torch.device | None = None, log=print,
                      progress=None, cnn_budget_s: float | None = None) -> dict:
    """Train the CNN (one per seed) and the logistic-regression baseline on all of one wave, and save them.

    Same recipe as the maps in run() (all valid cells, features standardized over the
    event's valid cells), so the saved models predict any area with predict_susceptibility().
    Writes cnn_seed<k>.pt, logreg.json and model.json (features, mean/std, clip ranges).

    `progress(stage, done, total)` reports training progress ("logreg", "cnn seed <k>"). With `cnn_budget_s`,
    the CNN stops after the first seed when all seeds would take longer than that (estimated from the
    first seed's time); model.json then lists one seed and "seeds_cut": true.
    """
    device = device or torch.device("cuda" if torch.cuda.is_available() else "cpu")
    out_dir = Path(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    names = variant_names(case["names"], variant)
    idx = [case["names"].index(n) for n in names]
    valid = case["valid"]
    raw = case["features"][idx]
    ranges = {n: [float(raw[names.index(n)][valid].min()), float(raw[names.index(n)][valid].max())]
              for n in CLIP_FEATURES if n in names}
    x, mean, std = standardize(raw, valid)
    x[:, ~valid] = 0.0
    y = np.where(valid, case["labels"][wave], -1).astype(np.int8)

    def cb(stage):
        return (lambda done, total: progress(stage, done, total)) if progress else None

    t0 = time.perf_counter()
    logreg = train_model("logreg", x, y, device, seeds[0], epochs, steps, on_epoch=cb("logreg"))
    lr_s = time.perf_counter() - t0
    (out_dir / "logreg.json").write_text(json.dumps({
        "weights": logreg.lin.weight.detach().cpu().numpy().ravel().tolist(),
        "bias": float(logreg.lin.bias.detach().cpu().item()), "features": names,
        "mean": mean.tolist(), "std": std.tolist(), "seed": int(seeds[0])}, indent=1), encoding="utf-8")
    log(f"logreg trained in {lr_s:.0f} s")

    cnn_files, cnn_s, cut = [], [], False
    for seed in seeds:
        t0 = time.perf_counter()
        model = train_model("cnn", x, y, device, seed, epochs, steps, on_epoch=cb(f"cnn seed {seed}"))
        cnn_s.append(time.perf_counter() - t0)
        f = f"cnn_seed{seed}.pt"
        torch.save(model.state_dict(), out_dir / f)
        cnn_files.append(f)
        log(f"cnn seed {seed} trained in {cnn_s[-1]:.0f} s")
        if cnn_budget_s is not None and len(cnn_s) == 1 and cnn_s[0] * len(seeds) > cnn_budget_s and len(seeds) > 1:
            cut = True
            log(f"{len(seeds)} CNN seeds would take about {cnn_s[0] * len(seeds):.0f} s (> {cnn_budget_s:.0f} s): 1 seed only")
            break
    seeds = tuple(seeds[:len(cnn_files)])

    meta = {
        "version": MODEL_VERSION, "created": time.strftime("%Y-%m-%dT%H:%M:%S"),
        "train_event": case.get("event"), "train_wave": wave, "variant": variant, "features": names,
        "mean": mean.tolist(), "std": std.tolist(), "clip_ranges": ranges,
        "cnn": {"arch": "smp Unet resnet18, encoder_depth 4, decoder (128, 64, 32, 16)", "files": cnn_files,
                "seeds": [int(s) for s in seeds], **({"seeds_cut": True} if cut else {})},
        "logreg": "logreg.json", "epochs": epochs, "steps_per_epoch": steps,
        "label_rule": {"flood_share": FLOOD_SHARE, "factor": FACTOR, "baseline": "before"},
        "label_counts": {"flooded": int((y == 1).sum()), "dry": int((y == 0).sum())},
        "train_seconds": {"logreg": lr_s, "cnn": cnn_s},
    }
    (out_dir / "model.json").write_text(json.dumps(meta, indent=1), encoding="utf-8")
    return meta


def load_saved_model(model_dir=MODEL_DIR, device: torch.device | None = None) -> dict:
    """The models written by train_saved_model: {"meta", "cnn": [modules], "logreg": module, "device"}."""
    model_dir = Path(model_dir)
    device = device or torch.device("cuda" if torch.cuda.is_available() else "cpu")
    meta_path = model_dir / "model.json"
    if not meta_path.exists():
        raise FileNotFoundError(f"no saved susceptibility model in {model_dir}; run "
                                "python -m src.susceptibility --save-model")
    meta = json.loads(meta_path.read_text(encoding="utf-8"))
    if meta.get("version") != MODEL_VERSION:
        raise ValueError(f"{meta_path}: model version {meta.get('version')}, this code reads {MODEL_VERSION}")
    n = len(meta["features"])
    cnns = []
    for f in meta["cnn"]["files"]:
        m = build("cnn", n)
        m.load_state_dict(torch.load(model_dir / f, map_location=device, weights_only=True))
        cnns.append(m.to(device).eval())
    lr = json.loads((model_dir / meta["logreg"]).read_text(encoding="utf-8"))
    if lr["features"] != meta["features"]:
        raise ValueError(f"{model_dir}: logreg.json and model.json list different features")
    logreg = LogReg(n)
    with torch.no_grad():
        logreg.lin.weight.copy_(torch.tensor(lr["weights"], dtype=torch.float32).view(1, n, 1, 1))
        logreg.lin.bias.fill_(lr["bias"])
    return {"meta": meta, "cnn": cnns, "logreg": logreg.to(device).eval(), "device": device}


def prepare_features(bundle: dict, feats: np.ndarray, names: list[str], valid: np.ndarray) -> tuple[np.ndarray, dict]:
    """Select the model's features by name, clip CLIP_FEATURES to the training range, standardize with the
    training mean/std. Returns (x [F, H, W], clip report: share of valid cells outside the range per feature)."""
    meta = bundle["meta"] if "meta" in bundle else bundle
    missing = [n for n in meta["features"] if n not in names]
    if missing:
        raise ValueError(f"the feature stack lacks {missing}")
    x = np.stack([feats[names.index(n)] for n in meta["features"]]).astype(np.float32)
    report = {}
    n_valid = max(1, int(valid.sum()))
    for n, (lo, hi) in (meta.get("clip_ranges") or {}).items():
        i = meta["features"].index(n)
        outside = valid & ((x[i] < lo) | (x[i] > hi))
        report[n] = {"range": [lo, hi], "outside_frac": float(outside.sum() / n_valid)}
        x[i] = np.clip(x[i], lo, hi)
    mean, std = np.asarray(meta["mean"], np.float32), np.asarray(meta["std"], np.float32)
    x = ((x - mean[:, None, None]) / std[:, None, None]).astype(np.float32)
    x[:, ~valid] = 0.0
    return x, report


def percentile_rank(x: np.ndarray, where: np.ndarray) -> np.ndarray:
    """Percentile rank (0-1] of x among the `where` cells (ties share the mean rank); NaN elsewhere."""
    out = np.full(x.shape, np.nan, np.float32)
    sel = where & np.isfinite(x)
    if sel.any():
        out[sel] = pd.Series(np.asarray(x)[sel]).rank(pct=True, method="average").to_numpy()
    return out


def rank_ensemble(cnn: np.ndarray, logreg: np.ndarray, where: np.ndarray,
                  cnn_weight: float = ENSEMBLE_CNN_WEIGHT) -> np.ndarray:
    """Rank average of two susceptibility maps over the `where` cells: the two models' probabilities are on
    different scales, so each is turned into a percentile rank first. NaN outside `where`."""
    if not 0.0 <= cnn_weight <= 1.0:
        raise ValueError(f"cnn_weight must be in [0, 1], got {cnn_weight}")
    return (cnn_weight * percentile_rank(cnn, where) + (1.0 - cnn_weight) * percentile_rank(logreg, where)).astype(np.float32)


def predict_susceptibility(bundle: dict, feats: np.ndarray, names: list[str], valid: np.ndarray) -> dict:
    """Susceptibility maps from landscape features alone (no flood labels needed).

    Returns {"cnn": mean of the seed CNNs, "logreg": baseline, "ensemble": their rank average
    (rank_ensemble, ENSEMBLE_CNN_WEIGHT), "clip": prepare_features report}; cnn/logreg are float32
    [H, W] probabilities and ensemble a 0-1 rank score, all NaN outside `valid`.
    """
    x, report = prepare_features(bundle, feats, names, valid)
    dev = bundle["device"]
    out = {"cnn": predict_array(bundle["cnn"], x, dev, tile=512, overlap=128, batch_size=4),
           "logreg": predict_array([bundle["logreg"]], x, dev, tile=512, overlap=128, batch_size=4)}
    for k in ("cnn", "logreg"):
        out[k] = out[k].astype(np.float32)
        out[k][~valid] = np.nan
    out["ensemble"] = rank_ensemble(out["cnn"], out["logreg"], valid)
    out["clip"] = report
    return out


def main() -> None:
    ap = argparse.ArgumentParser(description="Flood susceptibility: train on wave 1, predict wave 2.")
    ap.add_argument("--terrain", default=REPO / "data" / "indonesia" / EVENT / f"{EVENT}_terrain30m.tif", type=Path)
    ap.add_argument("--masks", default=REPO / "outputs" / EVENT, type=Path)
    ap.add_argument("--permanent", default=REPO / "data" / "indonesia" / EVENT / f"{EVENT}_jrc.tif", type=Path)
    ap.add_argument("--out", default=REPO / "outputs" / EVENT / "susceptibility", type=Path)
    ap.add_argument("--seeds", type=int, nargs="+", default=[0, 1, 2])
    ap.add_argument("--epochs", type=int, default=30)
    ap.add_argument("--steps", type=int, default=40)
    ap.add_argument("--quick", action="store_true", help="smoke run: 1 fold, 1 seed, 2 short epochs")
    ap.add_argument("--device", default=None)
    ap.add_argument("--transfer-to", default=None, metavar="EVENT",
                    help="instead of the CV: train on all of Demak wave 1 and predict this event (e.g. kalsel_2021)")
    ap.add_argument("--save-model", nargs="?", const=MODEL_DIR, default=None, type=Path, metavar="DIR",
                    help=f"instead of the CV: train the CNN seeds + logreg on all of wave 1 and save them "
                         f"(default {MODEL_DIR.relative_to(REPO)}) for predict_susceptibility()")
    ap.add_argument("--variant", default="terrain_only", choices=["terrain_only", "all"],
                    help="features of the saved model (--save-model only)")
    args = ap.parse_args()
    if args.save_model:
        if args.quick:
            args.seeds, args.epochs, args.steps = [0], 2, 10
        case = load_case(args.terrain, args.masks, args.permanent)
        meta = train_saved_model(case, args.save_model, args.variant, tuple(args.seeds), args.epochs, args.steps,
                                 device=torch.device(args.device) if args.device else None)
        print(f"saved {args.variant} model ({len(meta['features'])} features, CNN seeds {meta['cnn']['seeds']}) "
              f"-> {args.save_model}")
        return
    if args.transfer_to:
        if args.quick:
            args.seeds, args.epochs, args.steps = [0], 2, 10
        test = event_case(args.transfer_to)
        out = REPO / "outputs" / args.transfer_to / "susceptibility_transfer"
        s = transfer(event_case(EVENT), test, out, seeds=tuple(args.seeds), epochs=args.epochs, steps=args.steps,
                     device=torch.device(args.device) if args.device else None)
        for variant, models in s["results"].items():
            for kind, waves in models.items():
                for wave, m in waves.items():
                    print(f"{variant:12s} {kind:6s} -> {wave}: AUC {m['auc']['mean']:.3f} +/- {m['auc']['std']:.3f}, "
                          f"capture20 {m['capture20']['mean']:.2f} (random 0.20)")
        print("wrote", out)
        return
    folds = None
    if args.quick:
        args.seeds, args.epochs, args.steps, folds = [0], 2, 10, [0]
    case = load_case(args.terrain, args.masks, args.permanent)
    for w, y in case["labels"].items():
        print(f"{w}: {(y == 1).sum():,} flooded / {(y == 0).sum():,} dry cells (30 m), {(y < 0).sum():,} ignored")
    device = torch.device(args.device) if args.device else None
    s = run(case, args.out, tuple(args.seeds), args.epochs, args.steps, folds, device)
    for variant, models in s["results"].items():
        for kind, m in models.items():
            print(f"{variant:12s} {kind:6s}  wave2 held-out: AUC {m['wave2_heldout_auc']['mean']:.3f} "
                  f"+/- {m['wave2_heldout_auc']['std']:.3f}, capture20 {m['wave2_heldout_capture20']['mean']:.2f}")
    print("wrote", args.out)


if __name__ == "__main__":
    main()
