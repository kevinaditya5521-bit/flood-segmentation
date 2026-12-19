"""A combined flood-potential model from many areas in Java, judged fairly by leave-one-region-out (LORO).

    python -m src.multi_region --prepare                 # cases (E1 labels) + the fixed drop rules
    python -m src.multi_region --loro [--test REGION ...] [--parts cnn rl mlp rice]   # E1
    python -m src.multi_region --curve [--test REGION ...]                            # E2 learning curve
    python -m src.multi_region --finetune [--test REGION ...]                         # E3 local transfer learning
    python -m src.multi_region --all-regions                                          # the model for later (Jakarta)
    python -m src.multi_region --report                                               # tables, bootstrap, decision

Settings shared by every run (fixed before any result):
- terrain-only features (the main model's 14), trained on no-cropland labels (cells >= 50% cropland are not training
  examples), scored with the standard labels (as on the website) and, in addition, without cropland cells;
- balanced sampling: each patch picks a region uniformly, then an event of that region uniformly;
- the main model's number of steps (30 x 40, batch 16), AdamW, cosine schedule, rot/flip augmentation;
- validation and checkpoint choice on spatial blocks of the TRAINING regions only (fold-0 blocks of each training event,
  480 m buffer), never the test region;
- standardization (region-balanced mean/std) and clip ranges from the training data of each fold;
- CNN = the main model's small U-Net, seeds 0/1/2; RL = per-cell logistic regression with the same balanced
  sampling; Ensemble = 50/50 rank average; MLP = per-pixel 14 -> 64 -> 64 -> 1 (ReLU, dropout 0.2), seeds 0/1/2.
"""

from __future__ import annotations

import argparse
import copy
import itertools
import json
import time
from pathlib import Path

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from scipy import ndimage

from src.predict import predict_array
from src.susceptibility import (CLIP_FEATURES, MODEL_VERSION, PATCH, LogReg, _augment, average_precision, build,
                                capture, fold_masks, percentile_rank, rank_ensemble, roc_auc, variant_names)

REPO = Path(__file__).resolve().parents[1]
OUT = REPO / "outputs" / "susceptibility_experiments"
CACHE = OUT / "multi_region_cache"
SEEDS = (0, 1, 2)
STEPS, BATCH = 30 * 40, 16
EVAL_EVERY = 200
LR = {"cnn": 1e-3, "mlp": 1e-3, "logreg": 3e-2}
CROPLAND, CROP_SHARE = "wc_40", 0.5
MIN_FLOOD_CELLS = 500
POND_MAX = 0.30
CELL_KM2 = 0.0009

# region -> events (folder names under data/regions/, or "demak_w1"). The first event of each region is its
# "first flood" (E3). Events that fail the drop rules are removed by --prepare.
REGIONS = {
    "demak": ["demak_w1", "demak_2024", "demak_2024_16mar"],
    "cirebon": ["cirebon", "cirebon_2025_12"],
    "karawang": ["karawang"],
    "pekalongan": ["pekalongan"],
    "subang": ["subang_2021_02", "subang_2026_01"],
    "pati": ["pati_2023_03", "pati_2026_01"],
    "grobogan": ["grobogan_2025_03", "grobogan_2026_02"],
    "serang": ["serang_2026_01"],
    "kendal": ["kendal_2025_01", "kendal_2026_02"],
    "brebes": ["brebes_2024_02"],
    "ngawi_madiun": ["ngawi_madiun_2019_03", "ngawi_madiun_2025_03"],
}
# training never uses two dates of one flood wave: Demak's 16 Mar is the same wave as 28 Mar (test only)
TEST_ONLY = {"demak_2024_16mar"}
# Final holdout areas (chosen before any result): never used to train, validate, standardise or pick settings.
HOLDOUT = {"kendal", "brebes", "ngawi_madiun"}
# Holdout events dropped by the user's extra rule (doubtful signal: low-lying water fell at the flood pass),
# fixed before the holdout was scored.
HOLDOUT_DOUBTFUL = {"kendal_2025_01": "doubtful signal: low-lying land with VH < -20 dB fell from 5.7% (before, 28 Dec "
                                      "2024) to 4.8% at the flood pass (21 Jan 2025); only 12,324 flooded cells"}


# --------------------------------------------------------------------------- data


def _crop_share(c):
    return np.nan_to_num(c["features"][c["names"].index(CROPLAND)], nan=0.0)


def load_event(name: str, e1=None) -> dict:
    """Features, valid, labels and cropland of one event, cached as .npz (the radar model runs once per event)."""
    CACHE.mkdir(parents=True, exist_ok=True)
    f = CACHE / f"{name}.npz"
    if not f.exists():
        from src.susceptibility_experiments import demak_wave1_case, region_case
        c = demak_wave1_case() if name == "demak_w1" else region_case(name, e1)
        np.savez_compressed(f, features=c["features"], valid=c["valid"], y=c["labels"]["flood"],
                            names=np.array(c["names"]))
    d = np.load(f)
    c = {"name": name, "features": d["features"].astype(np.float32), "valid": d["valid"], "y": d["y"],
         "names": [str(n) for n in d["names"]]}
    c["crop"] = _crop_share(c) >= CROP_SHARE
    return c


def drop_rules(c: dict) -> dict:
    """The fixed drop rules on the E1 labels: < 500 flooded cells; irrigation (newly wet cropland median elevation
    > dry cropland + 5 m and > 15 m); > 30% of the flooded cells on fish ponds / swamp / mangrove / seasonal water."""
    y, names, x = c["y"], c["names"], c["features"]
    flooded, dry = y == 1, y == 0
    elev = x[names.index("elev")]
    wet_med = float(np.median(elev[flooded & c["crop"]])) if (flooded & c["crop"]).any() else None
    dry_med = float(np.median(elev[dry & c["crop"]])) if (dry & c["crop"]).any() else None
    occ = x[names.index("occurrence")]
    wetc = sum(np.nan_to_num(x[names.index(k)], nan=0.0) for k in ("wc_80", "wc_90", "wc_95"))
    pond = (wetc >= 0.5) | ((occ >= 0.10) & (occ < 0.50))
    pond_share = float(pond[flooded].mean()) if flooded.any() else 0.0
    reasons = []
    if flooded.sum() < MIN_FLOOD_CELLS:
        reasons.append(f"{int(flooded.sum())} flooded cells (< {MIN_FLOOD_CELLS})")
    if wet_med is not None and dry_med is not None and wet_med > dry_med + 5 and wet_med > 15:
        reasons.append(f"irrigation: wet cropland median {wet_med:.0f} m vs dry {dry_med:.0f} m")
    if pond_share > POND_MAX:
        reasons.append(f"{pond_share:.0%} of the flooded cells on ponds / swamp")
    return {"flooded_cells": int(flooded.sum()), "flooded_km2": float(flooded.sum() * CELL_KM2),
            "wet_cropland_median_m": wet_med, "dry_cropland_median_m": dry_med, "pond_share": pond_share,
            "crop_share_of_flooded": float(c["crop"][flooded].mean()) if flooded.any() else None,
            "keep": not reasons, "reasons": reasons}


def nocrop(y: np.ndarray, crop: np.ndarray) -> np.ndarray:
    out = y.copy()
    out[crop] = -1
    return out


# --------------------------------------------------------------------------- models


class MLP(nn.Module):
    """Per-pixel MLP (no spatial context): 1x1 convolutions F -> 64 -> 64 -> 1, ReLU, dropout 0.2."""

    def __init__(self, n_features: int, hidden: int = 64, dropout: float = 0.2):
        super().__init__()
        self.net = nn.Sequential(nn.Conv2d(n_features, hidden, 1), nn.ReLU(), nn.Dropout(dropout),
                                 nn.Conv2d(hidden, hidden, 1), nn.ReLU(), nn.Dropout(dropout), nn.Conv2d(hidden, 1, 1))

    def forward(self, x):
        return self.net(x)


def make_model(kind: str, n: int) -> nn.Module:
    return MLP(n) if kind == "mlp" else build(kind, n)


# --------------------------------------------------------------------------- folds and sampling


def fold_stats(events: list[dict], feat_idx: list[int], regions: dict[str, list[str]]):
    """Region-balanced mean/std of the training cells, and the clip ranges (min/max) of CLIP_FEATURES."""
    by_name = {e["name"]: e for e in events}
    m1, m2 = [], []
    for evs in regions.values():
        xs = np.concatenate([by_name[n]["features"][feat_idx][:, by_name[n]["valid"]] for n in evs if n in by_name], axis=1)
        m1.append(xs.mean(axis=1))
        m2.append((xs.astype(np.float64) ** 2).mean(axis=1))
    mean = np.mean(m1, axis=0)
    std = np.sqrt(np.maximum(np.mean(m2, axis=0) - mean ** 2, 0.0))
    std[std < 1e-6] = 1.0
    return mean.astype(np.float32), std.astype(np.float32)


def prep_x(c: dict, feat_idx, names, mean, std, clip):
    x = c["features"][feat_idx].copy()
    for n, (lo, hi) in clip.items():
        x[names.index(n)] = np.clip(x[names.index(n)], lo, hi)
    x = ((x - mean[:, None, None]) / std[:, None, None]).astype(np.float32)
    x[:, ~c["valid"]] = 0.0
    return x


class BalancedSampler:
    """Patch corners per event; draws a region uniformly, then an event of it uniformly, then a corner."""

    def __init__(self, items: list[dict], patch: int = PATCH, seed: int = 0):
        self.rng = np.random.default_rng(seed)
        self.patch = patch
        self.by_region: dict[str, list[int]] = {}
        self.corners = []
        for i, it in enumerate(items):
            y = it["y_train"]
            h, w = y.shape
            p = min(patch, h, w)
            frac = ndimage.uniform_filter((y >= 0).astype(np.float32), size=p, mode="constant")
            rr, cc = np.meshgrid(np.arange(0, h - p + 1, 8), np.arange(0, w - p + 1, 8), indexing="ij")
            f = frac[np.minimum(rr + p // 2, h - 1), np.minimum(cc + p // 2, w - 1)]
            keep = f >= 0.2 if (f >= 0.2).any() else f > 0
            self.corners.append(np.stack([rr[keep], cc[keep]], axis=1))
            if len(self.corners[-1]):
                self.by_region.setdefault(it["region"], []).append(i)
        self.regions = sorted(self.by_region)
        if not self.regions:
            raise ValueError("no labelled cells to train on")

    def draw(self) -> tuple[int, int, int]:
        r = self.regions[self.rng.integers(len(self.regions))]
        evs = self.by_region[r]
        i = evs[self.rng.integers(len(evs))]
        rc = self.corners[i][self.rng.integers(len(self.corners[i]))]
        return i, int(rc[0]), int(rc[1])


# --------------------------------------------------------------------------- training


def set_seed(seed: int):
    torch.manual_seed(seed)
    np.random.seed(seed)
    torch.backends.cudnn.deterministic = True
    torch.backends.cudnn.benchmark = False


def bce_auc(model, items, device, which: str):
    """Region-balanced validation BCE and AUC over the items' `which` masks (val blocks)."""
    losses, aucs = {}, {}
    for it in items:
        sel = it[which]
        if not sel.any():
            continue
        p = predict_array([model], it["x"], device, tile=512, overlap=128, batch_size=4)
        pv, yv = np.clip(p[sel], 1e-6, 1 - 1e-6), it["y_eval"][sel]
        losses.setdefault(it["region"], []).append(float(-(yv * np.log(pv) + (1 - yv) * np.log(1 - pv)).mean()))
        aucs.setdefault(it["region"], []).append(roc_auc(p[sel], yv))
    if not losses:
        return float("nan"), float("nan")
    return (float(np.mean([np.mean(v) for v in losses.values()])),
            float(np.nanmean([np.nanmean(v) for v in aucs.values()])))


def train(kind: str, items: list[dict], device, seed: int, steps: int = STEPS, lr: float | None = None,
          init: nn.Module | None = None, amp: bool = True, log=print, eval_every: int = EVAL_EVERY) -> tuple[nn.Module, dict]:
    """Train on balanced patches of the items' y_train; keep the checkpoint with the best validation AUC on the
    items' val masks. Returns (model, history)."""
    set_seed(seed)
    n = items[0]["x"].shape[0]
    model = (copy.deepcopy(init) if init is not None else make_model(kind, n)).to(device)   # never tune `init` in place
    lr = lr if lr is not None else LR[kind]
    pos = sum(int((it["y_train"] == 1).sum()) for it in items)
    neg = sum(int((it["y_train"] == 0).sum()) for it in items)
    pos_weight = torch.tensor(min(10.0, neg / max(pos, 1)), device=device)
    opt = torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=1e-4)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, steps)
    use_amp = amp and device.type == "cuda" and kind != "logreg"
    scaler = torch.amp.GradScaler("cuda", enabled=use_amp)
    sampler = BalancedSampler(items, seed=seed)
    xt = [torch.from_numpy(it["x"]) for it in items]
    yt = [torch.from_numpy(it["y_train"].astype(np.float32)) for it in items]
    p = sampler.patch
    hist = {"step": [], "val_loss": [], "val_auc": []}
    best, best_state = -1.0, None
    has_val = any(it["val"].any() for it in items)
    model.train()
    for step in range(1, steps + 1):
        xs, ys = [], []
        for _ in range(BATCH):
            i, r, c = sampler.draw()
            xb, yb = _augment(xt[i][:, r:r + p, c:c + p], yt[i][r:r + p, c:c + p])
            xs.append(xb)
            ys.append(yb)
        xb, yb = torch.stack(xs).to(device), torch.stack(ys).to(device)
        m = yb >= 0
        if m.any():
            with torch.autocast(device_type=device.type, enabled=use_amp):
                logits = model(xb)[:, 0]
            loss = F.binary_cross_entropy_with_logits(logits.float()[m], yb[m], pos_weight=pos_weight)
            opt.zero_grad(set_to_none=True)
            scaler.scale(loss).backward()
            scaler.step(opt)
            scaler.update()
        sched.step()
        if has_val and (step % eval_every == 0 or step == steps):
            model.eval()
            vl, va = bce_auc(model, items, device, "val")
            model.train()
            hist["step"].append(step)
            hist["val_loss"].append(vl)
            hist["val_auc"].append(va)
            if va > best:
                best = va
                best_state = {k: v.detach().clone() for k, v in model.state_dict().items()}
    if best_state is not None:
        model.load_state_dict(best_state)
    model.eval()
    hist["best_val_auc"] = best if has_val else None
    hist["best_step"] = hist["step"][int(np.argmax(hist["val_auc"]))] if has_val and hist["val_auc"] else steps
    return model, hist


# --------------------------------------------------------------------------- folds


def build_items(events: list[dict], region_of: dict[str, str], feat_idx, names, mean, std, clip, labels="nocrop"):
    """Training items: standardized x, training labels (outside the fold-0 val blocks + buffer), val masks."""
    items = []
    for c in events:
        y = c["y"].copy()
        y[~c["valid"]] = -1
        train_m, val_m = fold_masks(y.shape, 0)
        y_tr = nocrop(y, c["crop"]) if labels == "nocrop" else y
        y_tr = np.where(train_m, y_tr, -1).astype(np.int8)
        val = val_m & (y >= 0)
        items.append({"name": c["name"], "region": region_of[c["name"]], "x": prep_x(c, feat_idx, names, mean, std, clip),
                      "y_train": y_tr, "y_eval": np.where(y >= 0, y, 0).astype(np.float32), "val": val})
    return items


def scores(score: np.ndarray, y: np.ndarray, where: np.ndarray) -> dict:
    sel = where & (y >= 0) & np.isfinite(score)
    p, t = score[sel], y[sel]
    return {"auc": roc_auc(p, t), "top20": capture(p, t, 0.2), "top10": capture(p, t, 0.1),
            "ap": average_precision(p, t), "n_cells": int(t.size), "flooded": int((t == 1).sum())}


def score_event(maps: dict, c: dict) -> dict:
    """Standard labels (as the website: all valid cells) and, extra, without cropland cells."""
    out = {}
    for k, m in maps.items():
        out[k] = {"standard": scores(m, c["y"], c["valid"]), "nocrop": scores(m, c["y"], c["valid"] & ~c["crop"])}
    return out


def save_bundle(d: Path, cnns: list[nn.Module], lr_model: LogReg, names, mean, std, clip, meta_extra: dict):
    """Write a model folder that src.susceptibility.load_saved_model reads (model.json, cnn_seed*.pt, logreg.json)."""
    d.mkdir(parents=True, exist_ok=True)
    files = []
    for s, m in zip(SEEDS, cnns):
        f = f"cnn_seed{s}.pt"
        torch.save({k: v.float().cpu() for k, v in m.state_dict().items()}, d / f)
        files.append(f)
    (d / "logreg.json").write_text(json.dumps({
        "weights": lr_model.lin.weight.detach().cpu().numpy().ravel().tolist(),
        "bias": float(lr_model.lin.bias.detach().cpu().item()), "features": list(names),
        "mean": [float(v) for v in mean], "std": [float(v) for v in std], "seed": SEEDS[0]}, indent=1), encoding="utf-8")
    meta = {"version": MODEL_VERSION, "created": time.strftime("%Y-%m-%dT%H:%M:%S"), "train_wave": "flood",
            "variant": "terrain_only", "features": list(names), "mean": [float(v) for v in mean],
            "std": [float(v) for v in std], "clip_ranges": {k: [float(a), float(b)] for k, (a, b) in clip.items()},
            "cnn": {"arch": "smp Unet resnet18, encoder_depth 4, decoder (128, 64, 32, 16)", "files": files,
                    "seeds": list(SEEDS)}, "logreg": "logreg.json", "steps": STEPS, **meta_extra}
    (d / "model.json").write_text(json.dumps(meta, indent=1), encoding="utf-8")


def fold_setup(train_regions: dict[str, list[str]], events: dict[str, dict], names_all: list[str], labels="nocrop"):
    names = variant_names(names_all, "terrain_only")
    feat_idx = [names_all.index(n) for n in names]
    evs = [events[n] for evs_ in train_regions.values() for n in evs_ if n not in TEST_ONLY]
    regions = {r: [n for n in v if n not in TEST_ONLY] for r, v in train_regions.items()}
    mean, std = fold_stats(evs, feat_idx, regions)
    clip = {}
    for n in CLIP_FEATURES:
        i = names_all.index(n)
        clip[n] = (float(min(e["features"][i][e["valid"]].min() for e in evs)),
                   float(max(e["features"][i][e["valid"]].max() for e in evs)))
    region_of = {n: r for r, v in regions.items() for n in v}
    items = build_items(evs, region_of, feat_idx, names, mean, std, clip, labels)
    return {"names": names, "feat_idx": feat_idx, "mean": mean, "std": std, "clip": clip, "items": items}


def predict_maps(models: dict[str, list[nn.Module]], c: dict, setup: dict, device) -> dict:
    x = prep_x(c, setup["feat_idx"], setup["names"], setup["mean"], setup["std"], setup["clip"])
    maps = {}
    for k, ms in models.items():
        p = predict_array(ms, x, device, tile=512, overlap=128, batch_size=4).astype(np.float32)
        p[~c["valid"]] = np.nan
        maps[k] = p
    if "cnn" in maps and "logreg" in maps:
        maps["ensemble"] = rank_ensemble(maps["cnn"], maps["logreg"], c["valid"])
    return maps


# --------------------------------------------------------------------------- experiments


def regions_kept() -> dict[str, list[str]]:
    f = CACHE / "rules.json"
    if not f.exists():
        raise FileNotFoundError("run python -m src.multi_region --prepare first")
    rules = json.loads(f.read_text(encoding="utf-8"))
    return {r: v for r, v in rules["regions"].items() if v and r not in HOLDOUT}


def holdout_kept() -> dict[str, list[str]]:
    rules = json.loads((CACHE / "rules.json").read_text(encoding="utf-8"))
    return {r: v for r, v in rules["regions"].items() if v and r in HOLDOUT}


def load_all(regions, e1=None):
    return {n: load_event(n, e1) for v in regions.values() for n in v}


def main_model_maps(c, device):
    """The website's main model (Ensemble of Demak w1 CNN + LR), for comparison."""
    from src.susceptibility import MODEL_DIR, load_saved_model, predict_susceptibility
    b = load_saved_model(MODEL_DIR, device)
    s = predict_susceptibility(b, c["features"], c["names"], c["valid"])
    return {k: s[k] for k in ("cnn", "logreg", "ensemble")}


def loro_model_dir(test: str) -> Path:
    """The LORO model without `test`, a flat folder under outputs/susceptibility_experiments/ (a region.json
    history_model can name it)."""
    return OUT / f"loro_{test}"


def run_loro(test: str, regions, events, device, parts=("cnn", "rl", "mlp", "rice"), log=print, save_models=True):
    """E1 for one test region: train on all the other regions, score every event of the test region."""
    out_d = OUT / "loro" / test
    out_d.mkdir(parents=True, exist_ok=True)
    res_f = out_d / "results.json"
    res = json.loads(res_f.read_text(encoding="utf-8")) if res_f.exists() else {"test": test, "runs": {}, "events": {}}
    train_regions = {r: v for r, v in regions.items() if r != test}
    names_all = next(iter(events.values()))["names"]
    setup = fold_setup(train_regions, events, names_all, "nocrop")
    res["train_regions"] = sorted(train_regions)
    t_all = time.perf_counter()
    models = {}
    for kind, part, seeds in (("cnn", "cnn", SEEDS), ("logreg", "rl", SEEDS[:1]), ("mlp", "mlp", SEEDS)):
        if part not in parts:
            continue
        ms = []
        for s in seeds:
            t0 = time.perf_counter()
            m, h = train(kind, setup["items"], device, s, log=log)
            res["runs"][f"{kind}_s{s}"] = {"seconds": time.perf_counter() - t0, **h}
            log(f"[{test}] {kind} seed {s}: {time.perf_counter() - t0:.0f} s, best val AUC {h['best_val_auc']}")
            ms.append(m)
        models[kind] = ms
    if save_models and "cnn" in models and "logreg" in models:
        save_bundle(loro_model_dir(test), models["cnn"], models["logreg"][0], setup["names"], setup["mean"], setup["std"],
                    setup["clip"], {"train_event": "loro_without_" + test, "train_regions": sorted(train_regions),
                                    "labels": "nocrop", "sampling": "balanced per region, then per event"})
    rice_models = {}
    if "rice" in parts:   # the same, trained with the rice-field labels (Ensemble only)
        setup_r = fold_setup(train_regions, events, names_all, "standard")
        rice_models = {"cnn": [train("cnn", setup_r["items"], device, s, log=log)[0] for s in SEEDS],
                       "logreg": [train("logreg", setup_r["items"], device, SEEDS[0], log=log)[0]]}
    for n in regions[test]:
        c = events[n]
        maps = predict_maps({k: v for k, v in models.items()}, c, setup, device)
        if "cnn" in models:   # per-seed CNN range
            for i, m in enumerate(models["cnn"]):
                maps[f"cnn_s{SEEDS[i]}"] = predict_maps({"x": [m]}, c, setup, device)["x"]
            if "logreg" in maps:   # seed-0 ensemble: comparable with the one-seed learning-curve runs (E2)
                maps["ens_s0"] = rank_ensemble(maps[f"cnn_s{SEEDS[0]}"], maps["logreg"], c["valid"])
        if "mlp" in models:
            maps["mlp"] = maps.pop("mlp")
        mm = main_model_maps(c, device)
        maps.update({f"main_{k}": v for k, v in mm.items()})
        if rice_models:
            rm = predict_maps(rice_models, c, setup_r, device)
            maps["rice_ensemble"] = rm["ensemble"]
        res["events"][n] = score_event(maps, c)
        e = res["events"][n]
        log(f"[{test}] {n}: " + "  ".join(f"{k} {v['standard']['auc']:.3f}" for k, v in e.items() if not k.startswith("cnn_s")))
    res["seconds"] = time.perf_counter() - t_all
    res_f.write_text(json.dumps(res, indent=1, default=float), encoding="utf-8")
    return res


def run_curve(test: str, regions, events, device, log=print, seed: int = 0):
    """E2: train with k = 1 and k = 3 other regions (2 fixed random combinations each); CNN seed 0 + RL +
    Ensemble; k = all is E1. (The middle k was dropped to fit the time limit, decided before any result.)"""
    others = sorted(r for r in regions if r != test)
    rng = np.random.default_rng(1000 + sorted(regions).index(test))
    plan = []
    for k in (1, 3):
        if k < len(others):
            combos = set()
            while len(combos) < min(2, len(list(itertools.combinations(others, k)))):
                combos.add(tuple(sorted(rng.choice(others, k, replace=False))))
            plan += [(k, c) for c in sorted(combos)]
    out_f = OUT / "learning_curve" / f"{test}.json"
    out_f.parent.mkdir(parents=True, exist_ok=True)
    res = json.loads(out_f.read_text(encoding="utf-8")) if out_f.exists() else {"test": test, "runs": []}
    done = {(r["k"], tuple(r["train"])) for r in res["runs"]}
    names_all = next(iter(events.values()))["names"]
    for k, combo in plan:
        if (k, combo) in done:
            continue
        t0 = time.perf_counter()
        setup = fold_setup({r: regions[r] for r in combo}, events, names_all, "nocrop")
        models = {"cnn": [train("cnn", setup["items"], device, seed, log=log)[0]],
                  "logreg": [train("logreg", setup["items"], device, seed, log=log)[0]]}
        ev = {n: score_event(predict_maps(models, events[n], setup, device), events[n]) for n in regions[test]}
        res["runs"].append({"k": k, "train": list(combo), "events": ev, "seconds": time.perf_counter() - t0})
        log(f"[curve {test}] k={k} {combo}: " + ", ".join(f"{n} ens {v['ensemble']['standard']['auc']:.3f}" for n, v in ev.items()))
        out_f.write_text(json.dumps(res, indent=1, default=float), encoding="utf-8")
    return res


def run_finetune(test: str, regions, events, device, log=print, max_steps: int = 600, eval_every: int = 50):
    """E3: the LORO model without this region, fine-tuned on its FIRST event (CNN, LR / 10, steps chosen on val
    blocks inside the first event); the LR retrained with the first event added (balanced). Scored on the SECOND
    event, all / repeated / new flooding, against the local-history model, LORO alone and the memorizer."""
    from src.susceptibility import load_saved_model
    from src.susceptibility_experiments import split_new_repeat
    evs = regions[test]
    first, second = evs[0], evs[1] if test != "demak" else "demak_2024"
    if len(evs) < 2:
        return None
    c1, c2 = events[first], events[second]
    loro_dir = loro_model_dir(test)
    b = load_saved_model(loro_dir, device)
    names = b["meta"]["features"]
    names_all = c1["names"]
    feat_idx = [names_all.index(n) for n in names]
    mean, std = np.asarray(b["meta"]["mean"], np.float32), np.asarray(b["meta"]["std"], np.float32)
    clip = {k: tuple(v) for k, v in b["meta"]["clip_ranges"].items()}
    setup = {"names": names, "feat_idx": feat_idx, "mean": mean, "std": std, "clip": clip}
    region_of = {first: test}
    item = build_items([c1], region_of, feat_idx, names, mean, std, clip, "nocrop")
    tuned = []
    for s, m in zip(SEEDS, b["cnn"]):
        m2, h = train("cnn", item, device, s, steps=max_steps, lr=LR["cnn"] / 10, init=m, log=log, eval_every=eval_every)
        tuned.append(m2)
        log(f"[ft {test}] seed {s}: best step {h['best_step']}, val AUC {h['best_val_auc']}")
    # RL retrained with the first event added (balanced over regions)
    train_regions = {r: v for r, v in regions.items() if r != test}
    train_regions[test] = [first]
    setup_rl = fold_setup(train_regions, events, names_all, "nocrop")
    rl = train("logreg", setup_rl["items"], device, SEEDS[0], log=log)[0]
    maps = {"loro_ft": None}
    x2 = prep_x(c2, feat_idx, names, mean, std, clip)
    cnn_ft = predict_array(tuned, x2, device, tile=512, overlap=128, batch_size=4)
    x2r = prep_x(c2, setup_rl["feat_idx"], setup_rl["names"], setup_rl["mean"], setup_rl["std"], setup_rl["clip"])
    rl_ft = predict_array([rl], x2r, device, tile=512, overlap=128, batch_size=4)
    for a in (cnn_ft, rl_ft):
        a[~c2["valid"]] = np.nan
    maps = {"ft_cnn": cnn_ft, "ft_logreg": rl_ft, "ft_ensemble": rank_ensemble(cnn_ft, rl_ft, c2["valid"])}
    lm = predict_maps({"cnn": b["cnn"], "logreg": [b["logreg"]]}, c2, setup, device)
    maps.update({"loro_cnn": lm["cnn"], "loro_logreg": lm["logreg"], "loro_ensemble": lm["ensemble"]})
    local = local_history_model(test, first, events, device, log)
    if local is not None:
        from src.susceptibility import predict_susceptibility
        s = predict_susceptibility(local, c2["features"], c2["names"], c2["valid"])
        maps.update({"local_cnn": s["cnn"], "local_logreg": s["logreg"], "local_ensemble": s["ensemble"]})
    y1 = c1["y"]
    maps["memorizer"] = (y1 == 1).astype(np.float32)
    subsets = split_new_repeat(c2["y"], y1)
    res = {"test": test, "first": first, "second": second, "subsets": {}}
    for sub, ys in subsets.items():
        res["subsets"][sub] = {k: scores(v, ys, c2["valid"]) for k, v in maps.items()}
    out_f = OUT / "finetune" / f"{test}.json"
    out_f.parent.mkdir(parents=True, exist_ok=True)
    out_f.write_text(json.dumps(res, indent=1, default=float), encoding="utf-8")
    log(f"[ft {test}] all: " + ", ".join(f"{k} {v['auc']:.3f}" for k, v in res["subsets"]["all"].items()))
    return res


def local_history_model(test, first, events, device, log=print):
    """(1) local history: the website's history model (Demak: the main model; Cirebon: train_cirebon); for a new
    area, the same recipe (src.susceptibility.train_saved_model, CNN 3 seeds + RL) trained on its first event only."""
    from src.susceptibility import MODEL_DIR, load_saved_model, train_saved_model
    if test == "demak":
        return load_saved_model(MODEL_DIR, device)
    d = OUT / ("train_cirebon" if test == "cirebon" else f"train_{test}_first")
    if not (d / "model.json").exists():
        c = events[first]
        case = {"features": c["features"], "names": c["names"], "valid": c["valid"], "labels": {"flood": c["y"]},
                "event": first}
        train_saved_model(case, d, "terrain_only", SEEDS, wave="flood", device=device, log=log)
    return load_saved_model(d, device)


def run_all_regions(regions, events, device, log=print):
    """The combined model of ALL areas (CNN 3 seeds + RL), saved for later tests (Jakarta); not scored here."""
    names_all = next(iter(events.values()))["names"]
    setup = fold_setup(regions, events, names_all, "nocrop")
    cnns = [train("cnn", setup["items"], device, s, log=log)[0] for s in SEEDS]
    rl = train("logreg", setup["items"], device, SEEDS[0], log=log)[0]
    mlps = [train("mlp", setup["items"], device, s, log=log)[0] for s in SEEDS]
    d = OUT / "train_all_regions"
    save_bundle(d, cnns, rl, setup["names"], setup["mean"], setup["std"], setup["clip"],
                {"train_event": "all_regions", "train_regions": sorted(regions), "labels": "nocrop",
                 "sampling": "balanced per region, then per event", "mlp": [f"mlp_seed{s}.pt" for s in SEEDS]})
    for s, m in zip(SEEDS, mlps):   # the MLP baseline, kept beside the bundle for the holdout test
        torch.save(m.state_dict(), d / f"mlp_seed{s}.pt")
    log(f"saved {d}")


LOWLAND_HAND = 15.0   # "lowland" extra metric: valid cells with HAND <= 15 m (the screening's plausible-flood land)


def lowland_mask(c: dict) -> np.ndarray:
    return c["valid"] & (c["features"][c["names"].index("hand")] <= LOWLAND_HAND)


def run_holdout(device, log=print) -> dict:
    """Final holdout test (areas never used for training, validation, standardization or settings): the all-regions
    model (CNN, RL, Ensemble, MLP) against the main model (Ensemble Demak w1), standard / nocrop / lowland labels."""
    from src.susceptibility import load_saved_model
    d = OUT / "train_all_regions"
    b = load_saved_model(d, device)
    meta = b["meta"]
    names = meta["features"]
    setup = {"names": names, "mean": np.asarray(meta["mean"], np.float32), "std": np.asarray(meta["std"], np.float32),
             "clip": {k: tuple(v) for k, v in meta["clip_ranges"].items()}}
    mlps = []
    for s in SEEDS:
        m = make_model("mlp", len(names))
        m.load_state_dict(torch.load(d / f"mlp_seed{s}.pt", map_location=device))
        mlps.append(m.to(device).eval())
    rules = json.loads((CACHE / "rules.json").read_text(encoding="utf-8"))
    res = {"model": str(d), "train_regions": meta.get("train_regions"), "rules": {}, "events": {}}
    for r in sorted(HOLDOUT):
        for n in REGIONS[r]:
            res["rules"][n] = rules["events"].get(n, {"keep": False, "reasons": ["not labelled"]})
    for n, why in HOLDOUT_DOUBTFUL.items():
        res["rules"][n] = {**res["rules"].get(n, {}), "keep": False,
                           "reasons": res["rules"].get(n, {}).get("reasons", []) + [why]}
    for r, evs in holdout_kept().items():
        for n in evs:
            if n in HOLDOUT_DOUBTFUL:
                continue
            c = load_event(n)
            setup["feat_idx"] = [c["names"].index(k) for k in names]
            maps = predict_maps({"cnn": b["cnn"], "logreg": [b["logreg"]], "mlp": mlps}, c, setup, device)
            maps.update({f"main_{k}": v for k, v in main_model_maps(c, device).items()})
            low = lowland_mask(c)
            e = score_event(maps, c)
            for k, m in maps.items():
                e[k]["lowland"] = scores(m, c["y"], low)
            res["events"][n] = {"region": r, **e}
            log(f"[holdout] {n}: " + "  ".join(f"{k} {v['standard']['auc']:.3f}" for k, v in e.items()))
    (OUT / "holdout.json").write_text(json.dumps(res, indent=1, default=float), encoding="utf-8")
    return res


# --------------------------------------------------------------------------- report and decision


def region_means(res_by_region: dict, key: str, metric: str = "auc", labels: str = "standard") -> dict:
    """Per-region mean over its events (equal weight per event)."""
    out = {}
    for r, res in res_by_region.items():
        vals = [e[key][labels][metric] for e in res["events"].values() if key in e]
        if vals:
            out[r] = float(np.nanmean(vals))
    return out


def paired_bootstrap(diffs: list[float], n: int = 10_000, seed: int = 12345) -> dict:
    """95% CI of the mean of per-region differences, resampling regions with replacement (fixed seed)."""
    d = np.asarray(diffs, np.float64)
    rng = np.random.default_rng(seed)
    idx = rng.integers(0, len(d), size=(n, len(d)))
    means = d[idx].mean(axis=1)
    return {"mean": float(d.mean()), "lo": float(np.percentile(means, 2.5)), "hi": float(np.percentile(means, 97.5)),
            "n_regions": int(len(d)), "n_resamples": n, "seed": seed}


def decide(res_by_region: dict) -> dict:
    """The fixed rule: on the areas other than Demak, Ensemble LORO vs Ensemble Demak w1 (main model):
    (1) mean AUC gain >= 0.01, (2) bootstrap 95% CI lower bound > 0, (3) at most one area drops > 0.02 and none
    > 0.04, (4) mean top 20% does not drop. (5), time, is checked by hand."""
    rr = {r: v for r, v in res_by_region.items() if r != "demak"}
    a, b = region_means(rr, "ensemble"), region_means(rr, "main_ensemble")
    t_a, t_b = region_means(rr, "ensemble", "top20"), region_means(rr, "main_ensemble", "top20")
    regs = sorted(set(a) & set(b))
    diffs = [a[r] - b[r] for r in regs]
    boot = paired_bootstrap(diffs)
    drops = {r: a[r] - b[r] for r in regs}
    c1 = boot["mean"] >= 0.01
    c2 = boot["lo"] > 0
    c3 = sum(v < -0.02 for v in drops.values()) <= 1 and all(v >= -0.04 for v in drops.values())
    c4 = np.mean([t_a[r] for r in regs]) >= np.mean([t_b[r] for r in regs])
    return {"regions": regs, "loro_ensemble": a, "main_ensemble": b, "diff": drops, "bootstrap": boot,
            "top20_loro": float(np.mean([t_a[r] for r in regs])), "top20_main": float(np.mean([t_b[r] for r in regs])),
            "conditions": {"mean_gain_ge_0.01": bool(c1), "ci_lower_gt_0": bool(c2), "drops_ok": bool(c3),
                           "top20_not_down": bool(c4)},
            "replace_if_time_allows": bool(c1 and c2 and c3 and c4)}


def report(log=print) -> dict:
    regions = regions_kept()
    res = {}
    for r in regions:
        f = OUT / "loro" / r / "results.json"
        if f.exists():
            res[r] = json.loads(f.read_text(encoding="utf-8"))
    out = {"decision": decide(res) if len(res) > 1 else None, "per_region": {}}
    keys = ("ensemble", "cnn", "logreg", "mlp", "main_ensemble", "main_cnn", "main_logreg", "rice_ensemble")
    for r, rv in res.items():
        out["per_region"][r] = {k: {m: region_means({r: rv}, k, m).get(r) for m in ("auc", "top20", "top10", "ap")}
                                for k in keys}
        out["per_region"][r]["nocrop"] = {k: region_means({r: rv}, k, "auc", "nocrop").get(r) for k in keys}
        seeds = [region_means({r: rv}, f"cnn_s{s}").get(r) for s in SEEDS]
        out["per_region"][r]["cnn_seed_range"] = [min(v for v in seeds if v is not None), max(v for v in seeds if v is not None)] if any(seeds) else None
    (OUT / "multi_region_report.json").write_text(json.dumps(out, indent=1, default=float), encoding="utf-8")
    return out


def curve_summary(exclude=("demak",)) -> dict:
    """E2: per k, the mean (and min-max over test areas) of the per-area AUC of CNN (seed 0), RL and Ensemble;
    k = all comes from E1 (CNN seed 0, RL, their ensemble)."""
    regions = regions_kept()
    per = {}   # k -> kind -> {area: auc}
    for t in regions:
        if t in exclude:
            continue
        f = OUT / "learning_curve" / f"{t}.json"
        if f.exists():
            for run in json.loads(f.read_text(encoding="utf-8"))["runs"]:
                for kind in ("cnn", "logreg", "ensemble"):
                    v = np.nanmean([e[kind]["standard"]["auc"] for e in run["events"].values()])
                    per.setdefault(run["k"], {}).setdefault(kind, {}).setdefault(t, []).append(float(v))
        e1 = OUT / "loro" / t / "results.json"
        if e1.exists():
            r = json.loads(e1.read_text(encoding="utf-8"))
            k = len(r["train_regions"])
            for kind, key in (("cnn", "cnn_s0"), ("logreg", "logreg"), ("ensemble", "ens_s0")):
                vals = [e[key]["standard"]["auc"] for e in r["events"].values() if key in e]
                if vals:
                    per.setdefault(k, {}).setdefault(kind, {}).setdefault(t, []).append(float(np.nanmean(vals)))
    out = {}
    for k in sorted(per):
        out[k] = {}
        for kind, areas in per[k].items():
            v = [float(np.mean(x)) for x in areas.values()]
            out[k][kind] = {"mean": float(np.mean(v)), "min": float(np.min(v)), "max": float(np.max(v)), "n_areas": len(v)}
        if "cnn" in out[k] and "logreg" in out[k]:
            common = sorted(set(per[k]["cnn"]) & set(per[k]["logreg"]))
            out[k]["cnn_minus_rl"] = float(np.mean([np.mean(per[k]["cnn"][a]) - np.mean(per[k]["logreg"][a]) for a in common]))
    return out


def plot_curve(summary: dict, path: Path, lang: str = "en"):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    labels = {"en": {"cnn": "CNN (seed 0)", "logreg": "Logistic regression", "ensemble": "Ensemble (CNN + LR)",
                     "x": "number of training areas (k)", "y": "mean AUC on the held-out area",
                     "t": "More training areas: AUC on an unseen area (min-max band)"},
              "id": {"cnn": "CNN (seed 0)", "logreg": "Regresi logistik", "ensemble": "Ensemble (CNN + RL)",
                     "x": "jumlah daerah latih (k)", "y": "rata-rata AUC di daerah yang tidak dilatih",
                     "t": "Lebih banyak daerah latih: AUC di daerah baru (pita min-maks)"}}[lang]
    ks = sorted(int(k) for k in summary)
    fig, ax = plt.subplots(figsize=(6.4, 4.0))
    for kind, color in (("ensemble", "#cf511c"), ("cnn", "#2a78d6"), ("logreg", "#6b6b6b")):
        xs = [k for k in ks if kind in summary[k]]
        m = [summary[k][kind]["mean"] for k in xs]
        ax.plot(xs, m, "o-", color=color, label=labels[kind])
        ax.fill_between(xs, [summary[k][kind]["min"] for k in xs], [summary[k][kind]["max"] for k in xs],
                        color=color, alpha=0.12)
    ax.set_xlabel(labels["x"]); ax.set_ylabel(labels["y"]); ax.set_title(labels["t"], fontsize=10)
    ax.set_xticks(ks)
    ax.yaxis.set_major_locator(matplotlib.ticker.MultipleLocator(0.02))   # ticks that read exactly at 2 decimals
    if lang == "id":
        ax.yaxis.set_major_formatter(matplotlib.ticker.FuncFormatter(lambda v, _: f"{v:.2f}".replace(".", ",")))
    ax.grid(alpha=0.3); ax.legend(fontsize=8, frameon=False)
    fig.tight_layout()
    path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(path, dpi=130)
    plt.close(fig)


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    for f in ("prepare", "loro", "curve", "finetune", "all-regions", "report", "holdout"):
        ap.add_argument(f"--{f}", action="store_true")
    ap.add_argument("--test", nargs="+", default=None)
    ap.add_argument("--parts", nargs="+", default=["cnn", "rl", "mlp", "rice"])
    ap.add_argument("--device", default=None)
    args = ap.parse_args()
    device = torch.device(args.device or ("cuda" if torch.cuda.is_available() else "cpu"))
    if args.prepare:
        from src.predict import load_runs
        e1 = None
        rules = {"regions": {}, "events": {}}
        for r, evs in REGIONS.items():
            kept = []
            for n in evs:
                if n != "demak_w1" and not (REPO / "data" / "regions" / n / "region.json").exists():
                    rules["events"][n] = {"keep": False, "reasons": ["not downloaded / no region.json"]}
                    continue
                if not (CACHE / f"{n}.npz").exists() and n != "demak_w1" and e1 is None:
                    e1 = load_runs([REPO / "outputs" / f"e1_unet_s1_s{s}" for s in (42, 0, 1)], device)
                c = load_event(n, e1)
                rules["events"][n] = drop_rules(c)
                print(n, json.dumps(rules["events"][n]), flush=True)
                if rules["events"][n]["keep"]:
                    kept.append(n)
            rules["regions"][r] = kept
        CACHE.mkdir(parents=True, exist_ok=True)
        (CACHE / "rules.json").write_text(json.dumps(rules, indent=1), encoding="utf-8")
        print("regions kept:", {r: v for r, v in rules["regions"].items() if v})
    regions = regions_kept() if (args.loro or args.curve or args.finetune or args.all_regions) else None
    events = load_all(regions) if regions else None
    tests = args.test or (sorted(regions) if regions else [])
    if args.loro:
        for t in tests:
            run_loro(t, regions, events, device, tuple(args.parts))
    if args.curve:
        for t in tests:
            run_curve(t, regions, events, device)
    if args.finetune:
        for t in tests:
            if len(regions[t]) >= 2:
                run_finetune(t, regions, events, device)
    if args.all_regions:
        run_all_regions(regions, events, device)
    if args.holdout:
        run_holdout(device)
    if args.report:
        rep = report()
        cs = curve_summary()
        rep["learning_curve"] = cs
        if cs:
            for lang in ("en", "id"):
                plot_curve(cs, OUT / "learning_curve" / f"learning_curve_{lang}.png", lang)
        (OUT / "multi_region_report.json").write_text(json.dumps(rep, indent=1, default=float), encoding="utf-8")
        print(json.dumps({"decision": rep["decision"], "learning_curve": cs}, indent=1, default=float))


if __name__ == "__main__":
    main()
