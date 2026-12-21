"""Test your own area: flood potential from files the user brings (website "Uji daerah sendiri").

Two inputs, both GeoTIFFs in EPSG:4326 (the format of the Demak case-study files):

* **14 landscape features**, 30 m: the bands of src.gee.terrain.TERRAIN_BANDS in that order
  (elev, slope, hand, upa, occurrence, wc_10 ... wc_95), like
  data/indonesia/demak_2024/demak_2024_terrain30m.tif. log_upa and dist_river_km are derived here with
  src.susceptibility.derive_features (the training code), then the features are ordered as the model's
  model.json lists them.
* **Flood water map**, 10 m: E1 change classes (src.predict.CHANGE_CLASSES: 0 dry, 1 permanent / already
  water, 2 new flood water, 3 water receded, 255 NoData), like
  outputs/indonesia/demak_2024/demak_2024_wave1_change.tif. It becomes 30 m labels with the training
  rule (model.json label_rule): a cell is flooded when at least half of its 3x3 pixels are new water;
  cells that are mostly class 1 or 3 (water that was already there) or mostly NoData are ignored.

Two paths:

* ``new``      an area without a flood history: the combined 8-area model (train_all_regions), as is.
* ``history``  an area with an earlier flood: a history model is trained here on that flood with the
               recipe of the Demak wave 1 model (src.susceptibility.train_saved_model: logistic regression
               + CNN U-Net ResNet-18 seeds 0, 1, 2, 30 epochs x 40 steps, Ensemble = rank average 50/50).
               The combined 8-area model is scored beside it.

A test flood map, if given, scores the maps: AUC, average precision, and the share of flooded cells inside
the watch zone (top 20% of cells by score; a random map holds 20%), as src.susceptibility.score_map does.
"""

from __future__ import annotations

import json
import time
from pathlib import Path

import numpy as np
import rasterio
from rasterio.transform import array_bounds
from rasterio.warp import Resampling

from src.gee.terrain import TERRAIN_BANDS
from src.predict import MASK_NODATA
from src.region import (JRC_OCCURRENCE_MIN, OPEN_WATER_SHARE, SUS_MODELS, _same_grid, check_terrain_values, grid30,
                        rank_within, resample, top_zone)
from src.susceptibility import FACTOR, FLOOD_SHARE, coarsen, derive_features, predict_susceptibility, score_map

REPO = Path(__file__).resolve().parents[1]
EXAMPLES = REPO / "data" / "own_area_examples"      # ready-made inputs (scripts/make_own_area_examples.py)
JOBS = REPO / "outputs" / "own_area"                 # history models trained here, one folder per job

FEATURES_MAX_MB = 200
CHANGE_MAX_MB = 300
CHANGE_VALUES = (0, 1, 2, 3, MASK_NODATA)
EXPECTED_CRS = "EPSG:4326"
CELL_30M_DEG = 30.0 / 111320.0       # 30 m in degrees of latitude (the stacks use 0.000269 deg)
RES_TOL = 0.15                       # resolution may differ from 30 m / 10 m by this share
CNN_BUDGET_S = 180.0                 # history path: 1 CNN seed instead of 3 when 3 would take longer
HISTORY_SEEDS = (0, 1, 2)            # as in outputs/susceptibility_model/model.json
EPOCHS, STEPS = 30, 40


class InputError(ValueError):
    """A user file that does not match the format. The message says what is wrong; `code` and `params` let the
    website show it in either language (app.js OWN_ERRORS has one English template per code)."""

    def __init__(self, code: str, message: str, **params):
        super().__init__(message)
        self.code, self.params = code, {k: (str(v) if not isinstance(v, (int, float)) else v) for k, v in params.items()}


def note(code: str, message: str, **params) -> dict:
    """A remark shown under the result: {"code", "params", "text"} (text = English)."""
    return {"code": code, "params": params, "text": message}


# --------------------------------------------------------------------------- validation


def _check_size(path: Path, max_mb: float, what: str) -> None:
    mb = Path(path).stat().st_size / 1e6
    if mb > max_mb:
        raise InputError("size", f"{what}: the file is {mb:.0f} MB; the limit is {max_mb:.0f} MB",
                         what=what, mb=round(mb), max=round(max_mb))


def _check_crs(src, what: str) -> None:
    if src.crs is None:
        raise InputError("no_crs", f"{what}: the file has no CRS; it must be {EXPECTED_CRS}", what=what)
    if src.crs.to_string() != EXPECTED_CRS:
        raise InputError("crs", f"{what}: CRS is {src.crs.to_string()}; it must be {EXPECTED_CRS}", what=what,
                         crs=src.crs.to_string())


def _check_res(src, cell_deg: float, what: str, label: str) -> None:
    rx, ry = abs(src.res[0]), abs(src.res[1])
    if abs(rx - cell_deg) > RES_TOL * cell_deg or abs(ry - cell_deg) > RES_TOL * cell_deg:
        raise InputError("res", f"{what}: resolution is about {rx * 111320:.0f} m ({rx:.6f}°); it must be about "
                         f"{label} ({cell_deg:.6f}°)", what=what, m=round(rx * 111320), want=label)


def validate_features(path) -> tuple[np.ndarray, list[str], dict, list[str]]:
    """The 14-band feature stack: band count, names and order, CRS, 30 m, value ranges.

    Returns (array [14, H, W] float32 with NaN = NoData, names, profile, notes). Bands without names are
    taken in the expected order (with a note); named bands must be in that order."""
    what = "14-feature file"
    _check_size(path, FEATURES_MAX_MB, what)
    notes = []
    try:
        src = rasterio.open(path)
    except rasterio.errors.RasterioIOError as e:
        raise InputError("unreadable", f"{what}: not a readable GeoTIFF ({e})", what=what) from None
    with src:
        n = len(TERRAIN_BANDS)
        names = list(src.descriptions)
        if src.count != n:
            have = [x for x in names if x]
            missing = [b for b in TERRAIN_BANDS if b not in have] if have else []
            if missing:
                raise InputError("band_count_missing", f"{what}: {src.count} bands, expected {n}; missing: "
                                 f"{', '.join(missing)}", what=what, n=src.count, missing=", ".join(missing))
            raise InputError("band_count", f"{what}: {src.count} bands, expected {n} ({', '.join(TERRAIN_BANDS)})",
                             what=what, n=src.count, names=", ".join(TERRAIN_BANDS))
        if all(x is None for x in names):
            names = list(TERRAIN_BANDS)
            notes.append(note("unnamed", "The bands have no names, so they were read in the expected order "
                              f"({', '.join(TERRAIN_BANDS)}).", names=", ".join(TERRAIN_BANDS)))
        elif names != list(TERRAIN_BANDS):
            missing = [b for b in TERRAIN_BANDS if b not in names]
            extra = [str(x) for x in names if x not in TERRAIN_BANDS]
            if missing:
                raise InputError("band_missing", f"{what}: band names don't match; missing: {', '.join(missing)}"
                                 + (f" (found instead: {', '.join(extra)})" if extra else ""),
                                 what=what, missing=", ".join(missing), extra=", ".join(extra) or "–")
            i = next(i for i, (x, e) in enumerate(zip(names, TERRAIN_BANDS)) if x != e)
            raise InputError("band_order", f"{what}: bands in the wrong order: band {i + 1} is {names[i]}, expected "
                             f"{TERRAIN_BANDS[i]}", what=what, i=i + 1, got=names[i], want=TERRAIN_BANDS[i])
        _check_crs(src, what)
        _check_res(src, CELL_30M_DEG, what, "30 m")
        if min(src.shape) < 32:
            raise InputError("small", f"{what}: {src.width}×{src.height} cells is too small (at least 32 × 32)",
                             what=what, w=src.width, h=src.height)
        arr = src.read().astype(np.float32)
        profile = src.profile.copy()
        nd = src.nodata
    if nd is not None and np.isfinite(nd):
        arr[arr == nd] = np.nan
    try:
        check_terrain_values(arr, names, what)
    except ValueError as e:
        raise InputError("values", str(e), what=what, detail=str(e).split(": ", 1)[-1]) from None
    return arr, names, profile, notes


def validate_change(path, f_profile: dict, what: str = "flood water map") -> tuple[np.ndarray, dict]:
    """A 10 m change map (CHANGE_VALUES) over the same area as the feature stack (bounds within one 30 m cell)."""
    _check_size(path, CHANGE_MAX_MB, what)
    try:
        src = rasterio.open(path)
    except rasterio.errors.RasterioIOError as e:
        raise InputError("unreadable", f"{what}: not a readable GeoTIFF ({e})", what=what) from None
    with src:
        if src.count != 1:
            raise InputError("change_bands", f"{what}: {src.count} bands, expected 1 (0 dry, 1 water already there, "
                             "2 new flood water, 3 receded)", what=what, n=src.count)
        _check_crs(src, what)
        _check_res(src, CELL_30M_DEG / FACTOR, what, "10 m")
        bounds, profile = src.bounds, src.profile.copy()
        change = src.read(1)
        nd = src.nodata
    if nd is not None and np.isfinite(nd) and nd != MASK_NODATA:
        change = np.where(change == nd, MASK_NODATA, change)
    vals = np.unique(change)
    bad = [int(v) for v in vals if int(v) not in CHANGE_VALUES or v != int(v)]
    if bad:
        raise InputError("change_values", f"{what}: values {bad[:6]} are not change classes (0, 1, 2, 3, 255 = NoData)",
                         what=what, bad=", ".join(str(b) for b in bad[:6]))
    if not (change == 2).any() and not (change == 0).any():
        raise InputError("change_empty", f"{what}: no dry (0) or new flood water (2) pixels", what=what)
    fb = array_bounds(f_profile["height"], f_profile["width"], f_profile["transform"])   # W, S, E, N
    cell = abs(f_profile["transform"].a)
    off = [abs(a - b) for a, b in zip((bounds.left, bounds.bottom, bounds.right, bounds.top), fb)]
    if max(off) > cell + 1e-9:
        a = f"{fb[0]:.4f}, {fb[1]:.4f}, {fb[2]:.4f}, {fb[3]:.4f}"
        b = f"{bounds.left:.4f}, {bounds.bottom:.4f}, {bounds.right:.4f}, {bounds.top:.4f}"
        raise InputError("bounds", f"{what}: covers a different area from the 14-feature file (edges differ by up to "
                         f"{max(off) / cell:.1f} cells; at most 1 cell is allowed). Feature file: {a}; this file: {b} "
                         "(W, S, E, N)", what=what, cells=round(max(off) / cell, 1), a=a, b=b)
    return change.astype(np.uint8), profile


# --------------------------------------------------------------------------- labels and grids


def change_labels(change: np.ndarray, factor: int = FACTOR, share: float = FLOOD_SHARE) -> np.ndarray:
    """30 m labels from a 10 m change map, with the training rule (src.susceptibility.flood_labels):
    1 = at least `share` of the cell's valid pixels are new flood water (class 2), 0 = not, -1 = ignored
    (mostly water that was already there, class 1 or 3, or mostly NoData). The map is cropped to a
    multiple of `factor` first."""
    h, w = (change.shape[0] // factor) * factor, (change.shape[1] // factor) * factor
    c = change[:h, :w]
    valid = c != MASK_NODATA
    n_valid = coarsen(valid.astype(np.float32), factor)
    new_share = coarsen((c == 2).astype(np.float32), factor) / np.maximum(n_valid, 1e-6)
    already_share = coarsen(((c == 1) | (c == 3)).astype(np.float32), factor) / np.maximum(n_valid, 1e-6)
    y = (new_share >= share).astype(np.int8)
    y[(already_share >= 0.5) | (n_valid < 0.5)] = -1
    return y


def _onto_grid(arr, profile, shape, transform, crs):
    """Features onto the label grid (bilinear, as src.region does); identical grids are passed through."""
    if _same_grid(profile, shape, transform, crs):
        return arr, False
    return resample(arr, profile, shape, transform, crs, Resampling.bilinear), True


def load_inputs(features_path, change_paths: dict[str, Path | None]) -> dict:
    """Validate the files and put them on one 30 m grid: the first change map's grid coarsened 3x (as the
    website's region pipeline uses the radar grid), or the feature grid when there is no change map."""
    raw, names, f_prof, notes = validate_features(features_path)
    changes = {}
    for key, p in change_paths.items():
        if p is not None:
            changes[key] = validate_change(p, f_prof, {"train": "earlier flood map", "test": "test flood map"}[key])
    resampled = False
    if changes:
        ref = next(iter(changes.values()))[1]
        shape30, transform30 = grid30(ref)
        for key, (c, prof) in changes.items():
            if (prof["height"], prof["width"]) != (ref["height"], ref["width"]) or \
                    not np.allclose(tuple(prof["transform"])[:6], tuple(ref["transform"])[:6], atol=1e-9):
                raise InputError("grids", "the two flood water maps are on different grids; export both from the "
                                 "same area")
        raw, resampled = _onto_grid(raw, f_prof, shape30, transform30, ref["crs"])
        crs = ref["crs"]
    else:
        shape30, transform30, crs = raw.shape[1:], f_prof["transform"], f_prof["crs"]
    if resampled:
        notes.append(note("resampled", "The 14-feature file was resampled (bilinear) onto the flood map's 30 m grid."))
    feats, f_names, valid = derive_features(raw, names)
    labels = {}
    for key, (c, _) in changes.items():
        y = change_labels(c)[:shape30[0], :shape30[1]]
        y[~valid] = -1
        labels[key] = y
    occ = np.nan_to_num(raw[names.index("occurrence")], nan=0.0)
    open_water = np.nan_to_num(raw[names.index("wc_80")], nan=0.0) >= OPEN_WATER_SHARE
    land = valid & ~(occ >= JRC_OCCURRENCE_MIN) & ~open_water    # ranked cells (src.region: no-JRC rule)
    return {"features": feats, "names": f_names, "valid": valid, "land": land, "labels": labels,
            "shape": tuple(shape30), "transform": transform30, "crs": crs, "notes": notes,
            "change": {k: c for k, (c, _) in changes.items()}}


# --------------------------------------------------------------------------- models


def _maps(bundle, case) -> dict:
    sus = predict_susceptibility(bundle, case["features"], case["names"], case["valid"])
    ranks = {k: rank_within(sus[k], case["land"]) for k in SUS_MODELS}
    return {"sus": sus, "ranks": ranks, "zones": {k: top_zone(ranks[k]) for k in SUS_MODELS}}


def _scores(sus: dict, y: np.ndarray, valid: np.ndarray) -> dict | None:
    if not ((y == 1).any() and (y == 0).any()):
        return None
    return {k: score_map(sus[k], y, valid) for k in SUS_MODELS}


def train_history(case: dict, out_dir: Path, device, progress=None, log=print, seeds=HISTORY_SEEDS,
                  epochs: int = EPOCHS, steps: int = STEPS, budget_s: float | None = CNN_BUDGET_S) -> dict:
    """A history model trained on the earlier flood map, with the Demak wave 1 recipe; returns the loaded bundle."""
    from src.susceptibility import load_saved_model, train_saved_model

    y = case["labels"]["train"]
    if not (y == 1).any():
        raise InputError("no_flood_train", "earlier flood map: no 30 m cell is flooded (at least half new flood "
                         "water), so there is nothing to learn from")
    tr = {"features": case["features"], "names": case["names"], "valid": case["valid"], "labels": {"train": y},
          "event": "own_area"}
    train_saved_model(tr, out_dir, "terrain_only", tuple(seeds), epochs, steps, wave="train", device=device, log=log,
                      progress=progress, cnn_budget_s=budget_s)
    return load_saved_model(out_dir, device)


def run(mode: str, features_path, train_change=None, test_change=None, combined=None, out_dir: Path | None = None,
        device=None, progress=None, log=print, seeds=HISTORY_SEEDS, epochs: int = EPOCHS, steps: int = STEPS,
        budget_s: float | None = CNN_BUDGET_S) -> dict:
    """The whole thing for one request. `combined` = the loaded combined 8-area bundle.

    Returns {"summary": JSON-able results, "arrays": ranks/zones/labels for the pictures}."""
    import torch

    if mode not in ("new", "history"):
        raise InputError("mode", f"unknown mode {mode!r}")
    if mode == "history" and train_change is None:
        raise InputError("need_train", "'Has a flood history' needs the earlier flood map (the answer key the model "
                         "learns from)")
    device = device or torch.device("cuda" if torch.cuda.is_available() else "cpu")
    t: dict[str, float] = {}
    t0 = time.perf_counter()
    step = lambda s: progress and progress(s, 0, 1)  # noqa: E731
    step("validate")
    case = load_inputs(features_path, {"train": train_change if mode == "history" else None, "test": test_change})
    t["validate"] = time.perf_counter() - t0
    out = {"mode": mode, "shape_30m": list(case["shape"]), "notes": list(case["notes"]),
           "label_counts": {k: {"flooded": int((y == 1).sum()), "dry": int((y == 0).sum()), "ignored": int((y < 0).sum())}
                            for k, y in case["labels"].items()}}
    if mode == "history":
        t0 = time.perf_counter()
        bundle = train_history(case, Path(out_dir), device, progress, log, seeds, epochs, steps, budget_s)
        t["train"] = time.perf_counter() - t0
        meta = bundle["meta"]
        out["model"] = {"kind": "history", "label": "History model (trained here on the earlier flood)",
                        "cnn_seeds": meta["cnn"]["seeds"], "seeds_cut": bool(meta["cnn"].get("seeds_cut")),
                        "train_seconds": meta["train_seconds"], "epochs": meta["epochs"]}
    else:
        bundle = combined
        out["model"] = {"kind": "combined", "label": "Combined model, 8 areas", "cnn_seeds": bundle["meta"]["cnn"]["seeds"]}
    t0 = time.perf_counter()
    step("predict")
    m = _maps(bundle, case)
    t["predict"] = time.perf_counter() - t0
    clip = {k: v for k, v in m["sus"]["clip"].items() if v["outside_frac"] > 0.5}
    for feat, rep in clip.items():
        lo, hi = rep["range"]
        out["notes"].append(note("clip", f"{rep['outside_frac']:.0%} of the cells have {feat} outside the training "
                                 f"range ({lo:.0f}–{hi:.0f}); it was clipped, so treat the map with extra caution.",
                                 share=round(100 * rep["outside_frac"]), feat=feat, lo=round(lo), hi=round(hi)))
    t0 = time.perf_counter()
    out["scores"] = out["compare"] = None
    if "test" in case["labels"]:
        step("score")
        out["scores"] = _scores(m["sus"], case["labels"]["test"], case["valid"])
        if out["scores"] is None:
            out["notes"].append(note("no_flood_test", "The test flood map has no flooded 30 m cells, so the maps can't "
                                     "be scored."))
        if mode == "history" and combined is not None and out["scores"] is not None:
            sus_c = predict_susceptibility(combined, case["features"], case["names"], case["valid"])
            out["compare"] = {"label": "Combined model, 8 areas", "scores": _scores(sus_c, case["labels"]["test"], case["valid"])}
    t["score"] = time.perf_counter() - t0
    t["total"] = sum(t.values())
    out["timings_s"] = t
    land_cells = int(case["land"].sum())
    out["zone_cells"] = {k: int(m["zones"][k].sum()) for k in SUS_MODELS}
    out["land_cells"] = land_cells
    return {"summary": out, "arrays": {"ranks": m["ranks"], "zones": m["zones"], "labels": case["labels"],
                                       "change": case["change"]}}


def save_summary(summary: dict, path: Path) -> None:
    Path(path).write_text(json.dumps(summary, indent=1), encoding="utf-8")
