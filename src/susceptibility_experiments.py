"""Susceptibility experiments: do areas with a similar landscape help each other?

    python -m src.susceptibility_experiments            # -> outputs/susceptibility_experiments/

Every model is the same recipe as the main model (src.susceptibility.train_saved_model:
terrain only, CNN 3 seeds + logistic regression, standardized on its own training data),
saved under outputs/susceptibility_experiments/<train_...>/. The main model in
outputs/susceptibility_model/ is only read, never overwritten.

Labels of a prepared region (data/regions/<name>/) are built exactly as src.region does:
E1 water on the flood date minus JRC permanent water and the pre-flood water, minus water
with HAND > 15 m; a 30 m cell is flooded when at least half of its 10 m pixels are.
"Demak wave 1" (the main model's training data) uses src.susceptibility.load_case.

Also the rice-field analysis: which WorldCover classes the new flood water falls on, and
the scores with cropland-dominated cells left out.
"""

from __future__ import annotations

import argparse
import json
import time
from pathlib import Path

import numpy as np
import torch
from rasterio.warp import Resampling

from src import region as rg
from src.predict import MASK_NODATA, _check_same_grid, predict_array
from src.susceptibility import (ENSEMBLE_CNN_WEIGHT, MODEL_DIR, PATCH, coarsen, derive_features, flood_labels, load_case,
                                load_saved_model, prepare_features, rank_ensemble, score_map, train_saved_model)

REPO = Path(__file__).resolve().parents[1]
SUS_KINDS = ("cnn", "logreg", "ensemble")   # every result reports the CNN, the logistic regression and their rank average
EXP_ROOT = REPO / "outputs" / "susceptibility_experiments"
CROPLAND = "wc_40"
CROPLAND_SHARE = 0.5          # cells at least this share cropland count as "cropland" in the sensitivity test
WC_LABELS = {"wc_10": "tree", "wc_20": "shrub", "wc_30": "grass", "wc_40": "cropland", "wc_50": "built-up",
             "wc_60": "bare", "wc_80": "water", "wc_90": "wetland", "wc_95": "mangrove"}


# --------------------------------------------------------------------------- cases (features + labels)


def region_case(name: str, loaded_e1, root: Path | None = None, data_root: Path | None = None) -> dict:
    """Features, labels and land-cover layers of a prepared region, by the same steps as src.region.run_region."""
    root = root or rg.REGIONS_ROOT
    data_root = data_root or rg.DATA_ROOT
    files = rg.region_files(rg.get_region(name, root), root, data_root)
    p_flood = rg.validate_s1(files["s1_flood"])
    if files["s1_before"] is not None:
        _check_same_grid(p_flood, rg.validate_s1(files["s1_before"]), files["s1_flood"], files["s1_before"])
    terrain, t_names, p_terrain = rg.validate_terrain(files["terrain"])
    shape30, transform30 = rg.grid30(p_flood)
    shape10 = (shape30[0] * 3, shape30[1] * 3)
    crs, transform10 = p_flood["crs"], p_flood["transform"]
    terrain = rg.resample(terrain, p_terrain, shape30, transform30, crs, Resampling.bilinear)
    if files["jrc"] is not None:
        import rasterio
        with rasterio.open(files["jrc"]) as src:
            jrc_raw, p_jrc = src.read(1).astype(np.float32)[None], src.profile.copy()
        jrc = rg.resample(jrc_raw, p_jrc, shape10, transform10, crs, Resampling.nearest)[0]
        permanent = (np.nan_to_num(jrc, nan=0.0) >= 0.5).astype(np.uint8)
    else:
        occ = terrain[t_names.index("occurrence")]
        permanent = rg.upsample((np.nan_to_num(occ, nan=0.0) >= rg.JRC_OCCURRENCE_MIN).astype(np.uint8))
    hand10 = rg.upsample(np.nan_to_num(terrain[t_names.index("hand")], nan=0.0, neginf=0.0, posinf=0.0))
    water = rg._crop(rg.water_mask(loaded_e1, files["s1_flood"]), shape10)
    before = rg._crop(rg.water_mask(loaded_e1, files["s1_before"]), shape10) if files["s1_before"] else None
    nodata = water == MASK_NODATA
    if before is not None:
        nodata |= before == MASK_NODATA
    already = permanent == 1
    if before is not None:
        already = already | (before == 1)
    new = (water == 1) & ~nodata & ~already
    flood = np.where(nodata, MASK_NODATA, (new & ~(hand10 > rg.HAND_MAX_M)).astype(np.uint8)).astype(np.uint8)
    feats, names, valid = derive_features(terrain, t_names)
    base = before if before is not None else np.where(nodata, MASK_NODATA, 0).astype(np.uint8)
    y = flood_labels(base, [flood], permanent)
    y[~valid] = -1
    perm30 = coarsen(permanent.astype(np.float32)) >= 0.5
    open30 = np.nan_to_num(terrain[t_names.index("wc_80")], nan=0.0) >= rg.OPEN_WATER_SHARE
    return {"event": name, "features": feats, "names": names, "valid": valid, "labels": {"flood": y},
            "land": valid & ~perm30 & ~open30, "terrain": terrain, "terrain_names": t_names,
            "flood10": flood, "before10": before, "water10": water, "permanent10": permanent,
            "transform30": transform30, "crs": crs}


def demak_wave1_case() -> dict:
    """The main model's training data: Demak wave 1 labels from the saved E1 masks (src.susceptibility.load_case)."""
    d = REPO / "data" / "indonesia" / "demak_2024"
    case = load_case(d / "demak_2024_terrain30m.tif", REPO / "outputs" / "indonesia" / "demak_2024",
                     d / "demak_2024_jrc.tif")
    case["labels"] = {"flood": case["labels"]["wave1"]}
    return case


def combine_cases(cases: list[dict], gap: int = PATCH) -> dict:
    """Several training areas side by side in one raster, separated by `gap` unlabelled, invalid columns
    (so no training patch mixes two places across the seam more than the CNN's padding would)."""
    if len({tuple(c["names"]) for c in cases}) != 1:
        raise ValueError("the cases have different feature sets")
    h = max(c["valid"].shape[0] for c in cases)
    feats, valid, labels = [], [], []
    for i, c in enumerate(cases):
        f, v, y = c["features"], c["valid"], c["labels"]["flood"]
        ph = h - v.shape[0]
        f = np.pad(f, ((0, 0), (0, ph), (0, 0)))
        v = np.pad(v, ((0, ph), (0, 0)), constant_values=False)
        y = np.pad(y, ((0, ph), (0, 0)), constant_values=-1)
        if i:
            feats.append(np.zeros((f.shape[0], h, gap), f.dtype))
            valid.append(np.zeros((h, gap), bool))
            labels.append(np.full((h, gap), -1, y.dtype))
        feats.append(f)
        valid.append(v)
        labels.append(y)
    return {"event": "+".join(c["event"] for c in cases), "features": np.concatenate(feats, axis=2),
            "names": list(cases[0]["names"]), "valid": np.concatenate(valid, axis=1),
            "labels": {"flood": np.concatenate(labels, axis=1)}}


# --------------------------------------------------------------------------- scoring


def score_bundle(bundle: dict, case: dict, exclude: np.ndarray | None = None) -> dict:
    """AUC / AP / capture top 20% of the CNN ensemble (plus each seed) and the logistic regression on a case."""
    x, clip = prepare_features(bundle, case["features"], case["names"], case["valid"])
    dev = bundle["device"]
    where = case["valid"] if exclude is None else case["valid"] & ~exclude
    y = case["labels"]["flood"]
    seeds = [predict_array([m], x, dev, tile=512, overlap=128, batch_size=4) for m in bundle["cnn"]]
    ens = np.mean(seeds, axis=0)
    lr = predict_array([bundle["logreg"]], x, dev, tile=512, overlap=128, batch_size=4)
    mix = rank_ensemble(ens, lr, case["valid"])
    out = {"cnn": score_map(ens, y, where), "logreg": score_map(lr, y, where), "ensemble": score_map(mix, y, where),
           "clip": clip}
    per_seed = [score_map(s, y, where) for s in seeds]
    for k in ("auc", "ap", "capture20"):
        vals = [s[k] for s in per_seed]
        out["cnn"][f"{k}_seeds"] = [float(min(vals)), float(max(vals))]
    return out


def landcover_shares(case: dict) -> dict:
    """Share of the new flood water, and of the ranked land, on each WorldCover class (area-weighted at 30 m)."""
    t, names = case["terrain"], case["terrain_names"]
    n_flood = coarsen((case["flood10"] == 1).astype(np.float32))        # 0..1 share of each 30 m cell
    land = case["land"]
    out = {}
    for c, label in WC_LABELS.items():
        share = np.nan_to_num(t[names.index(c)], nan=0.0)
        out[label] = {"flood": float((n_flood * share).sum() / max(n_flood.sum(), 1e-9)),
                      "land": float(share[land].mean()) if land.any() else float("nan")}
    return out


def wet_share(mask10: np.ndarray | None, share30: np.ndarray, where30: np.ndarray, min_share: float = CROPLAND_SHARE):
    """Share of 10 m pixels that are water inside the 30 m cells where share30 >= min_share (and where30)."""
    if mask10 is None:
        return None
    cells = rg.upsample((share30 >= min_share) & where30)
    valid = cells & (mask10 != MASK_NODATA)
    return float(((mask10 == 1) & valid).sum() / max(valid.sum(), 1))


# --------------------------------------------------------------------------- experiments


def get_model(name: str, case_fn, device, seeds=(0, 1, 2), log=print) -> dict:
    """Load outputs/susceptibility_experiments/<name>/ or train it (terrain only, same recipe as the main model)."""
    d = EXP_ROOT / name
    if not (d / "model.json").exists():
        t0 = time.perf_counter()
        case = case_fn()
        meta = train_saved_model(case, d, "terrain_only", seeds, wave="flood", device=device, log=log)
        meta["train_areas"] = case["event"]
        (d / "model.json").write_text(json.dumps(meta, indent=1), encoding="utf-8")
        log(f"trained {name} in {time.perf_counter() - t0:.0f} s")
    return load_saved_model(d, device)


def mask_cropland(case: dict, share: float = CROPLAND_SHARE) -> dict:
    """A copy of a case whose cells with >= `share` cropland are not training examples (label -1).

    Uses the case's own wc_40 feature, so it works for region cases and Demak wave 1 alike.
    """
    crop = np.nan_to_num(case["features"][case["names"].index(CROPLAND)], nan=0.0) >= share
    y = case["labels"]["flood"].copy()
    y[crop] = -1
    return {**case, "labels": {"flood": y}, "event": f"{case['event']}(no cropland labels)"}


def area_case(area: str, loaded_e1) -> dict:
    """'demak_w1' (the main model's training data) or the name of a prepared region."""
    return demak_wave1_case() if area == "demak_w1" else region_case(area, loaded_e1)


def model_dir(name: str) -> Path:
    """'main' = the main model (read only); anything else = a folder under outputs/susceptibility_experiments/."""
    if name == "main":
        return MODEL_DIR
    if "/" in name or "\\" in name or name.startswith("."):
        raise ValueError(f"bad experiment folder name {name!r}")
    return EXP_ROOT / name


# --------------------------------------------------------------------------- new vs repeated flooding (Demak)


def labels_from_masks(flood: np.ndarray, before: np.ndarray, permanent: np.ndarray, hand10: np.ndarray,
                      valid30: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """30 m labels + 10 m new-flood mask from E1 masks, by the rule of src.region (minus permanent and
    before water, minus HAND > HAND_MAX_M)."""
    nodata = (flood == MASK_NODATA) | (before == MASK_NODATA)
    new = (flood == 1) & ~nodata & (permanent != 1) & (before != 1)
    flood10 = np.where(nodata, MASK_NODATA, (new & ~(hand10 > rg.HAND_MAX_M)).astype(np.uint8)).astype(np.uint8)
    y = flood_labels(before, [flood10], permanent)
    y[~valid30] = -1
    return y, flood10


def demak_masks_case(phases=("during", "before2", "during2"), baseline: str = "before") -> dict:
    """Demak features + labels per flood date from the saved E1 masks (outputs/indonesia/demak_2024/)."""
    import rasterio

    d = REPO / "data" / "indonesia" / "demak_2024"
    masks = REPO / "outputs" / "indonesia" / "demak_2024"
    terrain, t_names, prof = rg.validate_terrain(d / "demak_2024_terrain30m.tif")
    read = lambda p: rasterio.open(p).read(1)  # noqa: E731
    permanent = (read(d / "demak_2024_jrc.tif") >= 1).astype(np.uint8)
    hand10 = rg.upsample(np.nan_to_num(terrain[t_names.index("hand")], nan=0.0, neginf=0.0, posinf=0.0))
    feats, names, valid = derive_features(terrain, t_names)
    before = read(masks / f"demak_2024_{baseline}_e1_s1_mask.tif")
    labels, flood10 = {}, {}
    for ph in phases:
        labels[ph], flood10[ph] = labels_from_masks(read(masks / f"demak_2024_{ph}_e1_s1_mask.tif"), before,
                                                    permanent, hand10, valid)
    perm30 = coarsen(permanent.astype(np.float32)) >= 0.5
    open30 = np.nan_to_num(terrain[t_names.index("wc_80")], nan=0.0) >= rg.OPEN_WATER_SHARE
    return {"event": "demak_2024", "features": feats, "names": names, "valid": valid,
            "land": valid & ~perm30 & ~open30, "labels": labels, "flood10": flood10,
            "transform30": prof["transform"], "crs": prof["crs"]}


def split_new_repeat(y2: np.ndarray, y1: np.ndarray) -> dict[str, np.ndarray]:
    """Wave-2 labels three ways: all flooding; repeat (also flooded in wave 1) vs dry; new (not flooded
    in wave 1) vs dry. Cells of the other kind are left out (-1)."""
    repeat = (y2 == 1) & (y1 == 1)
    new = (y2 == 1) & ~repeat
    return {"all": y2, "repeat": np.where(new, -1, y2).astype(np.int8), "new": np.where(repeat, -1, y2).astype(np.int8)}


def scores_with_ties(score: np.ndarray, y: np.ndarray, where: np.ndarray, frac: float = 0.2) -> dict:
    """AUC / AP / capture for a score with many ties (e.g. a 0/1 map), ties broken at random in expectation:
    AP from one precision-recall step per distinct score, capture with the boundary group shared out."""
    from src.susceptibility import roc_auc

    sel = where & (y >= 0) & np.isfinite(score)
    s, t = score[sel].astype(np.float64), (y[sel] == 1)
    n, pos = t.size, int(t.sum())
    out = {"auc": roc_auc(s, t.astype(int)), "base_rate": float(t.mean()) if n else float("nan"), "n_cells": int(n)}
    if not pos:
        return out | {"ap": float("nan"), "capture20": float("nan")}
    vals, inv = np.unique(-s, return_inverse=True)          # distinct scores, highest first
    n_g = np.bincount(inv, minlength=len(vals))
    p_g = np.bincount(inv, weights=t, minlength=len(vals))
    tp, cnt = np.cumsum(p_g), np.cumsum(n_g)
    out["ap"] = float(((p_g / pos) * (tp / cnt)).sum())
    k = int(round(frac * n))
    full = cnt <= k
    got = p_g[full].sum()
    rest = k - (cnt[full][-1] if full.any() else 0)
    nxt = int(full.sum())
    if rest > 0 and nxt < len(vals):
        got += rest * p_g[nxt] / n_g[nxt]
    out["capture20"] = float(got / pos)
    return out


def new_vs_repeat(bundle: dict, case: dict, wave1: str = "during", wave2s=("during2", "before2")) -> dict:
    """Can the susceptibility model predict flooding that did NOT happen in wave 1? Compared with a
    'memorizer' that scores each cell 1 if it flooded in wave 1, else 0."""
    from src.predict import area_km2
    from src.susceptibility import capture

    x, _ = prepare_features(bundle, case["features"], case["names"], case["valid"])
    dev = bundle["device"]
    seeds = [predict_array([m], x, dev, tile=512, overlap=128, batch_size=4) for m in bundle["cnn"]]
    maps = {"cnn": np.mean(seeds, axis=0), "logreg": predict_array([bundle["logreg"]], x, dev, tile=512,
                                                                   overlap=128, batch_size=4)}
    maps["ensemble"] = rank_ensemble(maps["cnn"], maps["logreg"], case["valid"])
    y1 = case["labels"][wave1]
    memo = (y1 == 1).astype(np.float32)
    valid, t, crs = case["valid"], case["transform30"], case["crs"]
    out = {}
    for w2 in wave2s:
        y2 = case["labels"][w2]
        both = (y1 >= 0) & (y2 >= 0)
        inter, union = ((y1 == 1) & (y2 == 1) & both).sum(), (((y1 == 1) | (y2 == 1)) & both).sum()
        res = {"iou_wave1_wave2": float(inter / max(union, 1)),
               "share_of_wave2_also_wave1": float(((y2 == 1) & (y1 == 1)).sum() / max((y2 == 1).sum(), 1)),
               "subsets": {}}
        for name, ys in split_new_repeat(y2, y1).items():
            flooded = ys == 1
            row = {"flooded_cells": int(flooded.sum()), "flooded_km2": area_km2(flooded, t, crs),
                   "dry_cells": int((ys == 0).sum())}
            sel = valid & (ys >= 0)
            for k in SUS_KINDS:
                row[k] = score_map(maps[k], ys, valid)
                row[k]["capture10"] = capture(maps[k][sel & np.isfinite(maps[k])], ys[sel & np.isfinite(maps[k])], 0.1)
            per = [score_map(sd, ys, valid) | {"capture10": capture(sd[sel], ys[sel], 0.1)} for sd in seeds]
            for m in ("auc", "ap", "capture20", "capture10"):
                row["cnn"][f"{m}_seeds"] = [float(min(p[m] for p in per)), float(max(p[m] for p in per))]
            row["memorizer"] = scores_with_ties(memo, ys, valid)
            row["memorizer"]["capture10"] = scores_with_ties(memo, ys, valid, 0.1)["capture20"]
            res["subsets"][name] = row
        out[w2] = res
    out["_maps"] = maps
    return out


def plot_new_vs_repeat(case: dict, rank_cnn: np.ndarray, out_path, wave1: str = "during",
                       wave2s=("before2", "during2"), titles=None) -> Path:
    """Repeated flooding, new flooding and the CNN's top-20% zone, one panel per wave-2 date."""
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    from matplotlib.patches import Patch

    from app.render import hex_rgb, zone_outline

    zone = rg.top_zone(rank_cnn)
    edge = zone_outline(zone, width=2)
    y1 = case["labels"][wave1]
    fig, axes = plt.subplots(1, len(wave2s), figsize=(7 * len(wave2s), 7.4))
    for ax, w2, title in zip(np.atleast_1d(axes), wave2s, titles or wave2s):
        y2 = case["labels"][w2]
        rgb = np.empty(y2.shape + (3,), np.uint8)
        rgb[:] = hex_rgb("#f2efe6")
        rgb[~case["land"]] = hex_rgb("#d9d9d9")
        rgb[(y2 == 1) & (y1 == 1)] = hex_rgb("#1b3a5c")
        rgb[(y2 == 1) & (y1 != 1)] = hex_rgb("#eb6834")
        rgb[edge] = hex_rgb("#111111")
        ax.imshow(rgb, interpolation="nearest")
        ax.set_title(title, fontsize=12)
        ax.set_axis_off()
    fig.legend(handles=[Patch(color="#1b3a5c", label="repeat flood (also flooded in wave 1, 9 Feb)"),
                        Patch(color="#eb6834", label="new flood (not flooded in wave 1)"),
                        Patch(facecolor="white", edgecolor="#111111", label="edge of the CNN's top-20% zone (main model)"),
                        Patch(color="#d9d9d9", label="permanent / open water, not ranked")],
               loc="lower center", ncol=2, frameon=False, fontsize=10)
    fig.suptitle("Demak wave 2: repeated vs new flooding (radar, vs 28 Jan)", fontsize=13)
    fig.tight_layout(rect=(0, 0.07, 1, 0.96))
    out_path = Path(out_path)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out_path, dpi=150)
    plt.close(fig)
    return out_path


def zone_stats(score: np.ndarray, y1: np.ndarray, y2: np.ndarray, universe: np.ndarray, frac: float,
               ties: bool = False) -> dict:
    """The top-`frac` zone of `universe` cells by `score`, read against wave 1 and wave 2.

    dry_share     share of the zone that did not flood in wave 1 (the model's guesses for new places)
    hit_rate      share of those zone cells that flooded in wave 2
    base_rate     share of all universe cells not flooded in wave 1 that flooded in wave 2 (chance)
    With ties=True (a 0/1 score such as the wave-1 map), ties are broken at random, in expectation.
    """
    u = universe & (y2 >= 0)
    dry = u & (y1 != 1)
    base = float((y2[dry] == 1).mean()) if dry.any() else float("nan")
    n = int(u.sum())
    k = int(round(frac * n))
    out = {"frac": frac, "zone_cells": k, "base_rate": base}
    if not ties:
        idx = np.flatnonzero(u)
        top = idx[np.argsort(-score.ravel()[idx], kind="stable")[:k]]
        zone = np.zeros(u.size, bool)
        zone[top] = True
        zone = zone.reshape(u.shape)
        zd = zone & dry
        out.update(dry_share=float(zd.sum() / max(k, 1)),
                   hit_rate=float((y2[zd] == 1).mean()) if zd.any() else float("nan"), zone=zone)
        return out
    hi = u & (score > 0.5)                        # the cells the 0/1 score marks
    n_hi = int(hi.sum())
    if n_hi >= k:                                 # the zone is a random part of the marked cells
        dry_hi = int((hi & (y1 != 1)).sum())
        out.update(dry_share=dry_hi / max(n_hi, 1),
                   hit_rate=float((y2[hi & (y1 != 1)] == 1).mean()) if dry_hi else float("nan"))
        return out
    fill = k - n_hi                               # all marked cells + a random share of the others
    rest = u & ~hi
    dry_rest = rest & (y1 != 1)
    dry_in_zone = int((hi & (y1 != 1)).sum()) + fill * dry_rest.sum() / max(rest.sum(), 1)
    hits = int(((y2 == 1) & hi & (y1 != 1)).sum()) + fill * ((y2 == 1) & dry_rest).sum() / max(rest.sum(), 1)
    out.update(dry_share=float(dry_in_zone / max(k, 1)), hit_rate=float(hits / dry_in_zone) if dry_in_zone else float("nan"))
    return out


def _no_nan(obj):
    """NaN -> None (JSON null), since browsers can't parse NaN; recursively."""
    if isinstance(obj, dict):
        return {k: _no_nan(v) for k, v in obj.items()}
    if isinstance(obj, (list, tuple)):
        return [_no_nan(v) for v in obj]
    if isinstance(obj, (float, np.floating)) and not np.isfinite(obj):
        return None
    return obj


DEMAK_PANEL = {
    "key": "demak_2024", "json": "demak_new_vs_repeat.json", "tab": "Demak 2024 · 28 Mar",
    "title": "Did it predict new places, or just remember wave 1?",
    "intro": "Most of wave 2 flooded land that stayed dry in wave 1, so a map that only remembered wave 1 would miss "
             "it. Left: what the model learned from (wave 1). Middle: the flood potential from the landscape alone "
             "(main model: Ensemble of CNN + logistic regression; switch to compare). Right: wave 2 (28 Mar), split "
             "into places that flooded again and places that flooded for the first time.",
    "first": "wave 1", "second": "wave 2", "first_date": "2024-02-09", "second_date": "2024-03-28",
    "baseline_date": "2024-01-28", "second_baseline_date": "2024-01-28",
    "model": "main model (trained on Demak wave 1 only): CNN 3 seeds + logistic regression", "notes": [],
}


CIREBON_PANEL = {
    "key": "cirebon_2025_12", "json": "cirebon_new_vs_repeat.json", "tab": "Cirebon 2025",
    "title": "Did it predict new places, or just remember the January flood?",
    "intro": "A model trained only on Cirebon's January 2025 flood, asked where its December flood (13-15 December "
             "2025) would go. Left: what the model learned from (the January flood). Middle: the flood potential "
             "from the landscape alone (main model: Ensemble of CNN + logistic regression; switch to compare). "
             "Right: the December flood, split into places that flooded again and places that flooded for the "
             "first time.",
    "first": "January", "second": "December", "first_date": "2025-01-18", "second_date": "2025-12-17",
    "baseline_date": "2024-12-25", "second_baseline_date": "2025-11-11",
    "model": "Cirebon history model (trained on the January 2025 flood only): CNN 3 seeds + logistic regression",
    "model_label": "Cirebon history (Jan 2025)", "compare_label": "General model (Demak)",
    "notes": ["Weak signal: about 41 km² of new water in December (45,000 cells of 30 m), so these numbers are noisy.",
              "Different orbits: the January labels come from ascending track 25 (evening), the December labels from "
              "descending track 149 (morning, four days after the flood began).",
              "January was rice-planting season, so the training labels include a lot of paddy water.",
              "31% of the December flood cells fall on fish ponds or swamp (above the 30% limit used for new areas), "
              "so read the Cirebon Dec results with care."],
}
DEMAK16_PANEL = {
    **DEMAK_PANEL, "key": "demak_2024_16mar", "json": "demak16_new_vs_repeat.json",
    "tab": "Demak 2024 · 16 Mar (rain flood)",
    "intro": "Wave 2 began with heavy rain before breach 2: by 16 Mar the plain was already flooded, the widest water "
             "of the event. Left: what the model learned from (wave 1). Middle: the flood potential from the "
             "landscape alone (main model: Ensemble of CNN + logistic regression; switch to compare). Right: the "
             "16 Mar rain flood (against 28 Jan), split into places that flooded again (also in wave 1) and places "
             "that flooded for the first time.",
    "second": "wave 2 (16 Mar)", "second_date": "2024-03-16",
}
PANELS = {"demak": DEMAK_PANEL, "demak16": DEMAK16_PANEL, "cirebon": CIREBON_PANEL}
PANEL_ORDER = ["demak_2024", "demak_2024_16mar", "cirebon_2025_12"]   # tab order on the website
PANEL_KINDS = ("ensemble", "cnn", "logreg")                            # the maps a visitor can switch between


def first_second_case(first: str, second: str, loaded_e1, second_root: Path | None = None) -> dict:
    """One area, two floods: the features of the second region (same grid as the first) with labels
    {"first": ..., "second": ...}, each built by the region rule against its own pre-flood scene."""
    a = region_case(first, loaded_e1)
    b = region_case(second, loaded_e1, root=second_root)
    same = a["valid"].shape == b["valid"].shape and a["crs"] == b["crs"] and \
        np.allclose(tuple(a["transform30"])[:6], tuple(b["transform30"])[:6], rtol=0, atol=1e-9)
    if not same:
        raise ValueError(f"{first} and {second} are not on the same grid")
    return {**b, "event": f"{first}->{second}", "labels": {"first": a["labels"]["flood"], "second": b["labels"]["flood"]}}


SUBSET_METRICS = ("auc", "capture20", "capture10", "ap")


def subsets_table(sub: dict) -> dict:
    """{all|repeat|new: {kind: {auc, capture20, capture10, ap}, flooded_cells, flooded_km2}} from new_vs_repeat."""
    out = {}
    for name, row in sub.items():
        out[name] = {"flooded_cells": row["flooded_cells"], "flooded_km2": row["flooded_km2"]}
        for kind in (*PANEL_KINDS, "memorizer"):
            if kind in row:
                out[name][kind] = {m: row[kind].get(m) for m in SUBSET_METRICS}
    return out


def web_panel(bundle: dict, case: dict, assets: Path, wave1: str = "during", wave2: str = "during2",
              fracs=(0.2, 0.1), layer_px: int = 900, panel: dict | None = None, compare: dict | None = None) -> dict:
    """A website 'first flood -> second flood' panel: three PNG maps + the numbers, written to
    assets/<key>/nvr_*.png and assets/<json> (new files only), and listed in assets/new_vs_repeat_panels.json.
    `panel`: texts and dates (default: Demak wave 1 -> wave 2, DEMAK_PANEL). `compare`: another model's
    new_vs_repeat result for the same case (the "second" entry), shown as a comparison row in the subsets table."""
    panel = {**DEMAK_PANEL, **(panel or {})}
    from app.render import NODATA_COLOR, RISK_RAMP, hex_rgb, png_bytes, prob_map, thin, zone_outline

    res = new_vs_repeat(bundle, case, wave1, (wave2,))
    maps = res.pop("_maps")
    y1, y2 = case["labels"][wave1], case["labels"][wave2]
    valid = case["valid"]
    universe = valid & case["land"]
    memo = (y1 == 1).astype(np.float32)
    subsets = split_new_repeat(y2, y1)
    from src.susceptibility import capture

    def capture_new(score, frac, ties):
        if ties:
            return scores_with_ties(score, subsets["new"], valid, frac)["capture20"]
        sel = valid & (subsets["new"] >= 0) & np.isfinite(score)    # the rule of score_map / analysis B
        return capture(score[sel], subsets["new"][sel], frac)

    from src.susceptibility import MAIN_MAP

    main = MAIN_MAP if MAIN_MAP in PANEL_KINDS else "ensemble"   # the panel's default map and cards
    zones, cards = {kind: {} for kind in PANEL_KINDS}, {}
    for f in fracs:
        key = f"top{int(round(f * 100))}"
        cards[key] = {"frac": f}
        for kind in PANEL_KINDS:
            z = zone_stats(maps[kind], y1, y2, universe, f)
            zones[kind][key] = z.pop("zone")
            cards[key][kind] = {"new_flood_captured": capture_new(maps[kind], f, False), **z}
        z_memo = zone_stats(memo, y1, y2, universe, f, ties=True)
        cards[key]["memorizer"] = {"new_flood_captured": capture_new(memo, f, True), **z_memo}

    d = Path(assets) / panel["key"]
    d.mkdir(parents=True, exist_ok=True)
    grey, dry_c = hex_rgb(NODATA_COLOR), hex_rgb("#f2efe6")

    def base_rgb():
        rgb = np.empty(y1.shape + (3,), np.uint8)
        rgb[:] = dry_c
        rgb[~universe] = grey
        return rgb

    w1 = base_rgb()
    w1[y1 == 1] = hex_rgb("#2a78d6")
    k = max(1, int(np.ceil(max(y1.shape) / layer_px)))
    risk_files = {}
    for kind in PANEL_KINDS:
        risk_t = thin(prob_map(rg.rank_within(maps[kind], universe), ramp_hex=RISK_RAMP), layer_px).copy()
        for key, color in (("top20", "#ffffff"), ("top10", "#ffd84d")):
            if key in zones[kind]:
                risk_t[zone_outline(thin(zones[kind][key], layer_px))] = hex_rgb(color)
        risk_files[kind] = f"nvr_risk_{kind}.png"
        (d / risk_files[kind]).write_bytes(png_bytes(risk_t))
    w2 = base_rgb()
    w2[(y2 == 1) & (y1 == 1)] = hex_rgb("#1b3a5c")
    w2[(y2 == 1) & (y1 != 1)] = hex_rgb("#eb6834")
    files = {"wave1": "nvr_wave1.png", "risk": risk_files[main], "wave2": "nvr_wave2.png"}
    (d / files["wave1"]).write_bytes(png_bytes(thin(w1, layer_px)))
    (d / files["wave2"]).write_bytes(png_bytes(thin(w2, layer_px)))
    sub = res[wave2]["subsets"]
    out = {"event": panel["key"], "tab": panel["tab"], "title": panel["title"], "intro": panel["intro"],
           "first": panel["first"], "second": panel["second"],
           "wave1_date": panel["first_date"], "wave2_date": panel["second_date"],
           "baseline_date": panel["baseline_date"], "second_baseline_date": panel["second_baseline_date"],
           "model": panel["model"], "notes": panel["notes"], "thin": k, "main": main,
           "ensemble_cnn_weight": ENSEMBLE_CNN_WEIGHT,
           "images": {k2: f"assets/{panel['key']}/{v}" for k2, v in files.items()},
           "risk_images": {kind: f"assets/{panel['key']}/{f}" for kind, f in risk_files.items()},
           "kinds": list(PANEL_KINDS),
           "cards": cards, "iou_wave1_wave2": res[wave2]["iou_wave1_wave2"],
           "share_of_wave2_also_wave1": res[wave2]["share_of_wave2_also_wave1"],
           "cells": {"new": sub["new"]["flooded_cells"], "repeat": sub["repeat"]["flooded_cells"],
                     "new_km2": sub["new"]["flooded_km2"], "repeat_km2": sub["repeat"]["flooded_km2"]},
           "new_flood_auc": {kind: sub["new"][kind]["auc"] for kind in (*PANEL_KINDS, "memorizer")},
           "model_label": panel.get("model_label"),
           "subsets": subsets_table(sub),
           "compare": ({"label": panel.get("compare_label") or "General model", "subsets": subsets_table(compare["subsets"])}
                       if compare else None),
           "rule": "30 m cells; flooded = at least half of a cell's 10 m pixels are new water against the pre-flood "
                   "scene (E1, minus JRC permanent water, HAND > 15 m dropped). Zones: the top 20% / 10% of ranked "
                   "land by the selected map."}
    (Path(assets) / panel["json"]).write_text(json.dumps(_no_nan(out), indent=1, default=float), encoding="utf-8")
    idx_path = Path(assets) / "new_vs_repeat_panels.json"
    idx = json.loads(idx_path.read_text(encoding="utf-8")) if idx_path.exists() else []
    idx = [i for i in idx if i["json"] != panel["json"]] + [{"key": panel["key"], "tab": panel["tab"], "json": panel["json"]}]
    idx.sort(key=lambda i: PANEL_ORDER.index(i["key"]) if i["key"] in PANEL_ORDER else len(PANEL_ORDER))
    idx_path.write_text(json.dumps(idx, indent=1), encoding="utf-8")
    return out


def _flooded(m: dict) -> int:
    """Flooded cells behind a score_map result (0 when nothing was scored)."""
    return int(round(m["base_rate"] * m["n_cells"])) if m["n_cells"] else 0


def evaluate_region(case: dict, models: dict, crop_share: float = CROPLAND_SHARE) -> dict:
    """Score several saved models on one region's case, plus the rice-field analysis for each model.

    `models`: {label: (train areas, bundle)}. Rows carry the number of flooded and scored cells.
    """
    crop = np.nan_to_num(case["terrain"][case["terrain_names"].index(CROPLAND)], nan=0.0) >= crop_share
    rows, without = [], {}
    for label, (train, bundle) in models.items():
        s = score_bundle(bundle, case)
        s_nc = score_bundle(bundle, case, exclude=crop)
        for k in SUS_KINDS:
            m = s[k]
            rows.append({"model": label, "train": train, "kind": k, **m,
                         "flooded_cells": _flooded(m), "clip": s["clip"]})
            nc = s_nc[k]
            without[f"{label}/{k}"] = {**{x: nc[x] for x in ("auc", "ap", "capture20", "base_rate", "n_cells")},
                                      "flooded_cells": _flooded(nc)}
    rice = {"landcover": landcover_shares(case),
            "cropland_wet_before": wet_share(case["before10"], crop.astype(np.float32), case["land"]),
            "cropland_wet_flood": wet_share(case["water10"], crop.astype(np.float32), case["land"]),
            "cropland_new_flood": wet_share(case["flood10"], crop.astype(np.float32), case["land"]),
            "scores_without_cropland": without, "cropland_share_threshold": crop_share}
    return {"region": case["event"], "rows": rows, "rice": rice}


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--device", default=None)
    ap.add_argument("--test-region", nargs="+", default=None, metavar="NAME",
                    help="only score the main model and the saved Pantura model (Demak w1 + Cirebon) on these "
                         "prepared regions -> outputs/susceptibility_experiments/results_<name>.json; trains nothing")
    ap.add_argument("--train", nargs="+", default=None, metavar=("FOLDER", "AREA"),
                    help="train FOLDER (under outputs/susceptibility_experiments/) on AREA ... "
                         "(demak_w1 and/or prepared region names), side by side; skipped if it exists")
    ap.add_argument("--mask-cropland", action="store_true",
                    help="with --train: cells >= 50%% cropland are not training examples (still scored at test)")
    ap.add_argument("--eval", nargs="+", default=None, metavar="FOLDER",
                    help="score these saved models ('main' = the main model) on the --on region")
    ap.add_argument("--on", default=None, help="prepared region for --eval")
    ap.add_argument("--tag", default=None, help="results_<on>_<tag>.json (with --eval)")
    ap.add_argument("--new-vs-repeat", action="store_true",
                    help="Demak: can the main model predict wave-2 flooding that wave 1 did not have? "
                         "-> results_demak_new_vs_repeat.json + demak_new_vs_repeat.png")
    ap.add_argument("--web-panel", action="store_true",
                    help="write the website's Demak wave 1 -> wave 2 panel (3 PNGs + JSON) into app/static/assets/")
    ap.add_argument("--repeat-test", nargs=2, default=None, metavar=("FIRST", "SECOND"),
                    help="one area, two floods: score --models on SECOND split into repeated / new flooding vs FIRST")
    ap.add_argument("--models", nargs="+", default=["main"], help="with --repeat-test ('main' = the main model)")
    ap.add_argument("--second-root", default=None, type=Path, help="regions folder of SECOND (default data/regions)")
    ap.add_argument("--panel", default=None, choices=sorted(PANELS),
                    help="with --repeat-test: also write that website panel, with the first of --models")
    args = ap.parse_args()
    if args.repeat_test:
        from src.predict import load_runs

        device = torch.device(args.device) if args.device else torch.device("cuda" if torch.cuda.is_available() else "cpu")
        e1 = load_runs([REPO / "outputs" / f"e1_unet_s1_s{s}" for s in (42, 0, 1)], device)
        first, second = args.repeat_test
        case = first_second_case(first, second, e1, args.second_root)
        out = {}
        for m in args.models:
            bundle = load_saved_model(model_dir(m), device)
            r = new_vs_repeat(bundle, case, "first", ("second",))
            r.pop("_maps")
            out[m] = r["second"]
            print(f"== {m}: IoU first/second {r['second']['iou_wave1_wave2']:.3f}, "
                  f"{r['second']['share_of_wave2_also_wave1']:.1%} of the second flood also flooded in the first")
            for name, row in r["second"]["subsets"].items():
                c, l, mm, e = row["cnn"], row["logreg"], row["memorizer"], row["ensemble"]
                print(f"  {name:6s} {row['flooded_cells']:>8,} cells {row['flooded_km2']:6.1f} km2 | CNN AUC {c['auc']:.3f} "
                      f"[{c['auc_seeds'][0]:.3f}-{c['auc_seeds'][1]:.3f}] top20 {c['capture20']:.3f} top10 {c['capture10']:.3f} "
                      f"AP {c['ap']:.3f} | LR {l['auc']:.3f} {l['capture20']:.3f} {l['capture10']:.3f} {l['ap']:.3f} | "
                      f"ENS {e['auc']:.3f} {e['capture20']:.3f} {e['capture10']:.3f} {e['ap']:.3f} | "
                      f"memo {mm['auc']:.3f} {mm['capture20']:.3f} {mm['capture10']:.3f} {mm['ap']:.3f} | base {c['base_rate']:.3f}",
                      flush=True)
        EXP_ROOT.mkdir(parents=True, exist_ok=True)
        dest = EXP_ROOT / f"results_{first}_to_{second}.json"
        dest.write_text(json.dumps(out, indent=1, default=float), encoding="utf-8")
        print("wrote", dest)
        if args.panel:
            panel = web_panel(load_saved_model(model_dir(args.models[0]), device), case, REPO / "app" / "static" / "assets",
                              "first", "second", panel=PANELS[args.panel],
                              compare=out.get("main") if args.models[0] != "main" else None)
            for key, c in panel["cards"].items():
                for kind in (*PANEL_KINDS, "memorizer"):
                    z = c[kind]
                    hit = "–" if z["hit_rate"] is None or not np.isfinite(z["hit_rate"]) else f"{z['hit_rate']:.1%}"
                    print(f"  panel {key} {kind:9s} new in zone {z['new_flood_captured']:.1%} | dry in first "
                          f"{z['dry_share']:.1%} | hit {hit} | chance {z['base_rate']:.1%}")
        return
    if args.web_panel:
        device = torch.device(args.device) if args.device else torch.device("cuda" if torch.cuda.is_available() else "cpu")
        bundle, case = load_saved_model(MODEL_DIR, device), demak_masks_case()
        for wave2, panel in (("during2", DEMAK_PANEL), ("before2", DEMAK16_PANEL)):
            out = web_panel(bundle, case, REPO / "app" / "static" / "assets", "during", wave2, panel=panel)
            print(f"== {panel['tab']}")
            for key, c in out["cards"].items():
                for kind in (*PANEL_KINDS, "memorizer"):
                    z = c[kind]
                    hit = "–" if z["hit_rate"] is None or not np.isfinite(z["hit_rate"]) else f"{z['hit_rate']:.1%}"
                    print(f"  {key} {kind:9s} new in zone {z['new_flood_captured']:.1%} | dry in first {z['dry_share']:.1%} "
                          f"| hit {hit} | chance {z['base_rate']:.1%}")
        print("wrote", REPO / "app" / "static" / "assets" / "demak_new_vs_repeat.json")
        return
    if args.new_vs_repeat:
        device = torch.device(args.device) if args.device else torch.device("cuda" if torch.cuda.is_available() else "cpu")
        case = demak_masks_case()
        res = new_vs_repeat(load_saved_model(MODEL_DIR, device), case)
        maps = res.pop("_maps")
        rank = rg.rank_within(maps["cnn"], case["land"])
        png = plot_new_vs_repeat(case, rank, EXP_ROOT / "demak_new_vs_repeat.png",
                                 titles=["16 Mar (rain flood, day before breach 2)", "28 Mar (11 days after breach 2)"])
        EXP_ROOT.mkdir(parents=True, exist_ok=True)
        (EXP_ROOT / "results_demak_new_vs_repeat.json").write_text(json.dumps(res, indent=1, default=float),
                                                                   encoding="utf-8")
        for w2, r in res.items():
            print(f"== {w2}: IoU wave1/wave2 {r['iou_wave1_wave2']:.3f}, "
                  f"{r['share_of_wave2_also_wave1']:.1%} of wave-2 flooding also flooded in wave 1")
            for name, row in r["subsets"].items():
                c, l, m = row["cnn"], row["logreg"], row["memorizer"]
                print(f"  {name:6s} {row['flooded_cells']:>8,} cells {row['flooded_km2']:7.1f} km2 | "
                      f"CNN AUC {c['auc']:.3f} [{c['auc_seeds'][0]:.3f}-{c['auc_seeds'][1]:.3f}] cap {c['capture20']:.3f} "
                      f"AP {c['ap']:.3f} | LR AUC {l['auc']:.3f} cap {l['capture20']:.3f} AP {l['ap']:.3f} | "
                      f"memo AUC {m['auc']:.3f} cap {m['capture20']:.3f} AP {m['ap']:.3f} | base {c['base_rate']:.3f}")
        print("wrote", png)
        return
    from src.predict import load_runs

    device = torch.device(args.device) if args.device else torch.device("cuda" if torch.cuda.is_available() else "cpu")
    e1 = load_runs([REPO / "outputs" / f"e1_unet_s1_s{s}" for s in (42, 0, 1)], device)
    if args.train:
        folder, areas = args.train[0], args.train[1:]
        if not areas:
            ap.error("--train needs a folder name and at least one area")
        d = model_dir(folder)
        if folder == "main":
            ap.error("the main model is never retrained here")

        def case_fn():
            cases = [area_case(a, e1) for a in areas]
            if args.mask_cropland:
                cases = [mask_cropland(c) for c in cases]
            return cases[0] if len(cases) == 1 else combine_cases(cases)

        if (d / "model.json").exists():
            print(f"{folder}: already trained, skipped")
        else:
            get_model(folder, case_fn, device)
            meta = json.loads((d / "model.json").read_text(encoding="utf-8"))
            meta["mask_cropland"] = bool(args.mask_cropland)
            (d / "model.json").write_text(json.dumps(meta, indent=1), encoding="utf-8")
        return
    if args.eval:
        if not args.on:
            ap.error("--eval needs --on REGION")
        models = {}
        for f in args.eval:
            meta = json.loads((model_dir(f) / "model.json").read_text(encoding="utf-8"))
            models[f] = (meta.get("train_areas") or meta.get("train_event"), load_saved_model(model_dir(f), device))
        res = evaluate_region(region_case(args.on, e1), models)
        out = EXP_ROOT / f"results_{args.on}{'_' + args.tag if args.tag else ''}.json"
        out.write_text(json.dumps(res, indent=1, default=float), encoding="utf-8")
        for r in res["rows"]:
            seeds = f" [{r['auc_seeds'][0]:.3f}-{r['auc_seeds'][1]:.3f}]" if "auc_seeds" in r else ""
            print(f"{args.on}: {r['model']:32s} {r['kind']:6s} AUC {r['auc']:.3f}{seeds} cap {r['capture20']:.3f} "
                  f"AP {r['ap']:.3f} flooded {r['flooded_cells']:,}", flush=True)
        print("wrote", out)
        return
    if args.test_region:
        pantura = EXP_ROOT / "train_demak_w1+cirebon"
        models = {"main": ("Demak w1", load_saved_model(MODEL_DIR, device)),
                  "pantura": ("Demak w1 + Cirebon", load_saved_model(pantura, device))}
        for name in args.test_region:
            res = evaluate_region(region_case(name, e1), models)
            (EXP_ROOT / f"results_{name}.json").write_text(json.dumps(res, indent=1, default=float), encoding="utf-8")
            for r in res["rows"]:
                seeds = f" [{r['auc_seeds'][0]:.3f}-{r['auc_seeds'][1]:.3f}]" if "auc_seeds" in r else ""
                print(f"{name}: {r['model']:8s} {r['kind']:6s} AUC {r['auc']:.3f}{seeds} cap {r['capture20']:.3f} "
                      f"AP {r['ap']:.3f} flooded {r['flooded_cells']:,} / {r['n_cells']:,}", flush=True)
            print("wrote", EXP_ROOT / f"results_{name}.json")
        return
    EXP_ROOT.mkdir(parents=True, exist_ok=True)
    cases = {"cirebon": region_case("cirebon", e1), "demak_w2": region_case("demak_2024", e1)}

    main_model = load_saved_model(MODEL_DIR, device)
    models = {
        "main (Demak w1)": main_model,
        "train_cirebon": get_model("train_cirebon", lambda: cases["cirebon"], device),
        "train_demak_w1+cirebon": get_model("train_demak_w1+cirebon",
                                            lambda: combine_cases([demak_wave1_case(), cases["cirebon"]]), device),
    }
    runs = [  # (no, kind, model, test case, same group)
        ("ref", "place", "main (Demak w1)", "cirebon", True),
        ("B1.1", "place", "train_cirebon", "demak_w2", True),
        ("ref", "time", "main (Demak w1)", "demak_w2", True),
        ("B2.6", "time", "train_demak_w1+cirebon", "demak_w2", True),
    ]
    rows = []
    for no, kind, m, test, same in runs:
        s = score_bundle(models[m], cases[test])
        for k in SUS_KINDS:
            rows.append({"no": no, "kind": kind, "train": m, "test": test, "same_group": same, "model": k,
                         **{x: s[k][x] for x in s[k]}, "clip": s["clip"]})
        print(f"{no:5s} {kind:5s} {m:24s} -> {test:9s} CNN AUC {s['cnn']['auc']:.3f} "
              f"[{s['cnn']['auc_seeds'][0]:.3f}-{s['cnn']['auc_seeds'][1]:.3f}] cap {s['cnn']['capture20']:.3f} | "
              f"LR AUC {s['logreg']['auc']:.3f} cap {s['logreg']['capture20']:.3f}", flush=True)

    # rice fields: land cover of the new flood water, wet cropland on each date, scores without cropland
    rice = {}
    for test in ("cirebon", "demak_w2"):
        c = cases[test]
        crop = np.nan_to_num(c["terrain"][c["terrain_names"].index(CROPLAND)], nan=0.0)
        s_all = score_bundle(main_model, c)
        s_nocrop = score_bundle(main_model, c, exclude=crop >= CROPLAND_SHARE)
        rice[test] = {
            "landcover": landcover_shares(c),
            "cropland_wet_before": wet_share(c["before10"], crop, c["land"]),
            "cropland_wet_flood": wet_share(c["water10"], crop, c["land"]),
            "cropland_new_flood": wet_share(c["flood10"], crop, c["land"]),
            "scores_all": {k: {x: s_all[k][x] for x in ("auc", "ap", "capture20", "base_rate", "n_cells")}
                           for k in SUS_KINDS},
            "scores_without_cropland": {k: {x: s_nocrop[k][x] for x in ("auc", "ap", "capture20", "base_rate", "n_cells")}
                                        for k in SUS_KINDS},
        }
    out = {"rows": rows, "rice": rice, "cropland_share_threshold": CROPLAND_SHARE,
           "note": "Kalimantan events are not on this machine, so B1.2-B1.5 were not run."}
    (EXP_ROOT / "results.json").write_text(json.dumps(out, indent=1, default=float), encoding="utf-8")
    print(json.dumps(rice, indent=1, default=float))
    print("wrote", EXP_ROOT / "results.json")


if __name__ == "__main__":
    main()
