"""Test a new area: radar flood map + flood susceptibility for any region prepared on disk.

    python -m src.region --region demak_2024            # -> outputs/regions/demak_2024/

A region is a folder data/regions/<name>/ with a region.json that names its files
(see REGION_KEYS). Paths in region.json are relative to that folder and must stay
inside data/, so a region name never turns into an arbitrary path.

Steps (each one is timed):
  1. validate   the S1 scene(s) and the 14-band landscape stack (src.gee.terrain.TERRAIN_BANDS,
                looked up by band name, never by position) and their value ranges
  2. resample   the landscape stack onto the 30 m grid that is the S1 10 m grid coarsened 3x
                (bilinear), and JRC permanent water onto the 10 m grid (nearest). With no JRC
                file, permanent water is estimated from the stack's occurrence band (>= 90)
  3. water      E1 (U-Net, S1, 3 seeds) on the flood scene, and on the before scene if there is one
  4. new water  water - JRC permanent water (- water before, if given)
  5. HAND       drop new water where HAND > HAND_MAX_M (hill shadow and other false water)
  6. risk       susceptibility from the landscape alone: the saved CNN seeds (main model), the
                logistic-regression baseline and their rank-average ensemble
                (src.susceptibility.predict_susceptibility, ENSEMBLE_CNN_WEIGHT)
  7. score      AUC, average precision and the share of flooded cells in the top 20% of the
                ranking, against the radar flood map of step 5

The risk maps are shown as ranks within the region (top 20% = the 20% of land the
model rates most at risk), never as absolute probabilities. Permanent water (JRC) and open
water (WorldCover water share >= OPEN_WATER_SHARE, e.g. the sea beyond JRC's reach) are not ranked.
"""

from __future__ import annotations

import argparse
import json
import time
from pathlib import Path

import numpy as np
import rasterio
from rasterio.transform import Affine
from rasterio.warp import Resampling, reproject

from src.gee.terrain import TERRAIN_BANDS
from src.predict import MASK_NODATA, _check_same_grid, _read_s1, area_km2, load_inputs, predict_array, write_mask
from src.susceptibility import (CAPTURE_FRAC, ENSEMBLE_CNN_WEIGHT, FACTOR, MAIN_MAP, coarsen, derive_features,
                                flood_labels, score_map)

REPO = Path(__file__).resolve().parents[1]
REGIONS_ROOT = REPO / "data" / "regions"
CACHE_ROOT = REPO / "outputs" / "regions_unet"   # results with the website's U-Net; outputs/regions/ keeps E1's
DATA_ROOT = REPO / "data"            # region files must resolve inside this folder

HAND_MAX_M = 15.0                    # new water above this height above the nearest drainage is dropped
JRC_OCCURRENCE_MIN = 90.0            # occurrence (0-100) counted as permanent water when no JRC file exists
TOP_FRAC = CAPTURE_FRAC              # the high-risk zone: this share of the region's land
OUT_OF_RANGE_WARN = 0.5              # warn when more than this share of cells is outside Demak's range
TRAIN_AREA_NAMES = {"demak_2024": "Demak", "cirebon": "Cirebon"}   # for the out-of-range warning
OPEN_WATER_SHARE = 0.5               # WorldCover water share at which a 30 m cell is open water, not land
                                     # (JRC GSW does not reach far offshore, so the open sea can be missing from it)
THRESHOLD = 0.5                      # water probability -> water
SUS_MODELS = ("cnn", "logreg", "ensemble")   # potential maps: CNN, logistic regression, their rank average

REGION_KEYS = {"s1_flood": True, "s1_before": False, "terrain": True, "jrc": False}   # file key -> required
# plausible value ranges per landscape band; MERIT Hydro (hand, upa) is undefined (-inf) over the sea
TERRAIN_RANGES = {"elev": (-500.0, 9000.0), "slope": (0.0, 90.0), "hand": (0.0, 10000.0), "upa": (0.0, 1e8),
                  "occurrence": (0.0, 100.0)}
NONFINITE_OK = ("hand", "upa")
WC_RANGE = (0.0, 1.0)


# --------------------------------------------------------------------------- regions on disk


def list_regions(root: Path = REGIONS_ROOT) -> dict[str, dict]:
    """{name: region.json content} for every data/regions/<name>/region.json."""
    out = {}
    for p in sorted(Path(root).glob("*/region.json")):
        try:
            meta = json.loads(p.read_text(encoding="utf-8"))
        except (OSError, json.JSONDecodeError):
            continue
        meta["name"] = p.parent.name
        out[p.parent.name] = meta
    return out


def get_region(name: str, root: Path = REGIONS_ROOT) -> dict:
    regions = list_regions(root)
    if name not in regions:   # names are looked up in the list, never used as a path
        raise KeyError(f"unknown region {name!r}; known: {sorted(regions)}")
    return regions[name]


def history_model(region: dict) -> dict | None:
    """The region's own susceptibility model (the "history rule"), from region.json:

        "history_model": {"folder": "train_cirebon", "label": "...", "compare_label": "..."}

    `folder` names a model under outputs/susceptibility_experiments/ (trained on an earlier flood of the same
    area). The website then uses that model as the main model here and scores the general model (the
    saved main model) beside it. None when the region has no such rule."""
    h = region.get("history_model")
    from src.susceptibility_experiments import model_dir
    if not h:
        if region.get("main_model") == "demak_w1":   # Demak: the main (Demak wave 1) model is its history model
            return None
        return default_model()
    folder = str(h["folder"])
    path = model_dir(folder)             # validates the name: a folder under outputs/susceptibility_experiments/
    if folder == "main":
        raise ValueError("history_model.folder must be an experiment folder, not the main model")
    return {"folder": folder, "dir": path, "label": h.get("label") or folder,
            "compare_label": h.get("compare_label") or DEFAULT_MODEL["compare_label"], "rule": h.get("rule")}


# Model choice for the flood-potential map (team decision, Dec 2026):
#   area with its own earlier flood  -> its history model ("history_model" in region.json)
#   area in the combined model's training set without a history -> the LORO model without it ("history_model")
#   any other area (new areas, the final-test areas, anything added later) -> DEFAULT_MODEL below
# The Demak wave 1 model (outputs/susceptibility_model/, the "main model" of src.susceptibility) is scored
# beside it everywhere as the comparison. Demak itself ("main_model": "demak_w1") keeps the Demak w1 model.
DEFAULT_MODEL = {
    "folder": "train_all_regions",
    "label": "Combined model, 8 areas",
    "compare_label": "Demak w1 model (comparison)",
    "rule": ("Combined model: CNN 3 seeds + logistic regression, terrain only, trained on all eight areas of the "
             "combined model (Demak, Cirebon, Karawang, Pekalongan, Subang, Pati, Grobogan, Serang). This area was "
             "not used in training. The Demak wave 1 model is scored beside it for comparison."),
}


def default_model() -> dict | None:
    """The combined 8-area model for an area without its own rule; None when that model is not on disk
    (then the Demak wave 1 main model is used, as before)."""
    from src.susceptibility_experiments import model_dir
    path = model_dir(DEFAULT_MODEL["folder"])
    if not (path / "model.json").exists():
        return None
    return {**DEFAULT_MODEL, "dir": path, "default": True}


def region_files(region: dict, root: Path = REGIONS_ROOT, data_root: Path = DATA_ROOT) -> dict[str, Path | None]:
    """Absolute paths of the region's files; required ones must exist, all must lie inside data_root."""
    base = (Path(root) / region["name"]).resolve()
    files = region.get("files") or {}
    unknown = set(files) - set(REGION_KEYS)
    if unknown:
        raise ValueError(f"region {region['name']}: unknown file keys {sorted(unknown)}; use {sorted(REGION_KEYS)}")
    out = {}
    for key, required in REGION_KEYS.items():
        rel = files.get(key)
        if not rel:
            if required:
                raise ValueError(f"region {region['name']}: region.json has no '{key}' file")
            out[key] = None
            continue
        p = (base / rel).resolve()
        if not p.is_relative_to(Path(data_root).resolve()):
            raise ValueError(f"region {region['name']}: {key} points outside {data_root}")
        if not p.exists():
            raise FileNotFoundError(f"region {region['name']}: {key} file {rel} not found")
        out[key] = p
    return out


# --------------------------------------------------------------------------- validation


def validate_s1(path) -> dict:
    """Profile of an S1 scene: 2 bands (VV, VH in dB) with a CRS."""
    with rasterio.open(path) as src:
        if src.count != 2:
            raise ValueError(f"{Path(path).name}: expected 2 bands (VV, VH in dB), got {src.count}")
        if src.crs is None:
            raise ValueError(f"{Path(path).name}: no CRS, so it can't be lined up with the landscape layers")
        if min(src.shape) < 3 * 4:
            raise ValueError(f"{Path(path).name}: {src.width}×{src.height} px is too small")
        return src.profile.copy()


def validate_terrain(path) -> tuple[np.ndarray, list[str], dict]:
    """The 14-band landscape stack, checked by band name and value range. Returns (array, names, profile)."""
    with rasterio.open(path) as src:
        names = list(src.descriptions)
        if src.count != len(TERRAIN_BANDS):
            raise ValueError(f"{Path(path).name}: expected {len(TERRAIN_BANDS)} bands {TERRAIN_BANDS}, got {src.count}")
        if any(n is None for n in names):
            raise ValueError(f"{Path(path).name}: bands have no names; name them {TERRAIN_BANDS} "
                             "(the band order is never assumed)")
        if sorted(names) != sorted(TERRAIN_BANDS):
            missing = sorted(set(TERRAIN_BANDS) - set(names))
            extra = sorted(set(names) - set(TERRAIN_BANDS))
            raise ValueError(f"{Path(path).name}: band names don't match; missing {missing}, unexpected {extra}")
        if src.crs is None:
            raise ValueError(f"{Path(path).name}: no CRS")
        arr = src.read().astype(np.float32)
        profile = src.profile.copy()
        nd = src.nodata
    if nd is not None and np.isfinite(nd):
        arr[arr == nd] = np.nan
    profile["open_sea_filled_cells"] = check_terrain_values(arr, names, Path(path).name)
    return arr, names, profile


def check_terrain_values(arr: np.ndarray, names: list[str], label: str) -> int:
    """Value checks of a 14-band landscape stack (in place: open sea beyond WorldCover gets wc_80 = 1).
    Returns the number of open-sea cells filled; raises ValueError naming the band that is wrong."""
    # Open sea beyond ESA WorldCover's coverage: the DEM is defined (0 m) but every land-cover band is
    # NoData. Those cells are open water, so they get wc_80 = 1 (and are never ranked); WorldCover
    # NoData on land above sea level is still an error below.
    wc_idx = [i for i, n in enumerate(names) if n.startswith("wc_")]
    elev = arr[names.index("elev")]
    sea = np.isfinite(elev) & (elev <= 0) & ~np.isfinite(arr[wc_idx]).any(axis=0)
    if sea.any():
        for i in wc_idx:
            arr[i][sea] = 1.0 if names[i] == "wc_80" else 0.0
    for i, n in enumerate(names):
        b = arr[i]
        fin = np.isfinite(b)
        if n not in NONFINITE_OK and n != "elev" and (~fin).any():
            # slope, occurrence and land cover are defined wherever the DEM is
            fin_elev = np.isfinite(arr[names.index("elev")])
            if (~fin & fin_elev).any():
                raise ValueError(f"{label}: band {n} has NoData where the DEM is defined")
        if not fin.any():
            if n in NONFINITE_OK:
                continue
            raise ValueError(f"{label}: band {n} has no valid values")
        lo, hi = TERRAIN_RANGES.get(n, WC_RANGE)
        bmin, bmax = float(b[fin].min()), float(b[fin].max())
        tol = 1e-3 * max(1.0, hi - lo)
        if bmin < lo - tol or bmax > hi + tol:
            raise ValueError(f"{label}: band {n} ranges {bmin:g}..{bmax:g}, outside the plausible {lo:g}..{hi:g}"
                             + (" (land-cover bands are class shares 0-1)" if n.startswith("wc_") else ""))
    return int(sea.sum())


# --------------------------------------------------------------------------- grids


def grid30(profile: dict) -> tuple[tuple[int, int], Affine]:
    """(shape, transform) of the 30 m grid: the 10 m grid cropped to a multiple of 3, cells 3x larger."""
    h, w = profile["height"] // FACTOR, profile["width"] // FACTOR
    return (h, w), profile["transform"] * Affine.scale(FACTOR)


def _same_grid(profile: dict, shape, transform, crs) -> bool:
    return (profile["height"], profile["width"]) == tuple(shape) and profile["crs"] == crs and \
        np.allclose(tuple(profile["transform"])[:6], tuple(transform)[:6], rtol=0, atol=1e-9)


def resample(arr: np.ndarray, profile: dict, shape, transform, crs, method: Resampling) -> np.ndarray:
    """[C, H, W] onto another grid (NaN = NoData). Identical grids are passed through untouched."""
    if _same_grid(profile, shape, transform, crs):
        return arr
    src = np.where(np.isfinite(arr), arr, np.nan).astype(np.float32)
    out = np.full((arr.shape[0],) + tuple(shape), np.nan, np.float32)
    for i in range(arr.shape[0]):
        reproject(src[i], out[i], src_transform=profile["transform"], src_crs=profile["crs"], src_nodata=np.nan,
                  dst_transform=transform, dst_crs=crs, dst_nodata=np.nan, resampling=method)
    return out


def _crop(a: np.ndarray, shape) -> np.ndarray:
    return a[..., :shape[0], :shape[1]]


def upsample(a: np.ndarray, factor: int = FACTOR) -> np.ndarray:
    """30 m cells -> 10 m pixels by repetition (the grids are nested, so this is exact nearest)."""
    return np.repeat(np.repeat(a, factor, axis=-2), factor, axis=-1)


# --------------------------------------------------------------------------- pipeline


def water_mask(loaded, s1_path, batch_size: int = 4, lock=None) -> np.ndarray:
    """Water mask (0 dry, 1 water, 255 NoData) for one S1 scene, with a loaded seed ensemble."""
    from src.utils.device import amp_enabled

    models, cfg, dev = loaded
    image, invalid, _ = load_inputs(cfg, s1_path)
    use_amp = amp_enabled(dev, cfg["train"].get("amp", "auto"))
    if lock is not None:
        with lock:
            prob = predict_array(models, image, dev, batch_size=batch_size, use_amp=use_amp)
    else:
        prob = predict_array(models, image, dev, batch_size=batch_size, use_amp=use_amp)
    mask = (prob > cfg.get("threshold", THRESHOLD)).astype(np.uint8)
    mask[invalid] = MASK_NODATA
    return mask


def rank_within(score: np.ndarray, where: np.ndarray) -> np.ndarray:
    """Percentile rank (0-1] of `score` among the `where` cells; NaN elsewhere. Ties share the mean rank."""
    import pandas as pd

    out = np.full(score.shape, np.nan, np.float32)
    sel = where & np.isfinite(score)
    if sel.any():
        out[sel] = pd.Series(score[sel]).rank(pct=True, method="average").to_numpy()
    return out


def top_zone(rank: np.ndarray, frac: float = TOP_FRAC) -> np.ndarray:
    """The high-risk zone: cells in the top `frac` of the ranking."""
    return np.isfinite(rank) & (rank > 1.0 - frac)


def run_region(name: str, loaded_e1, bundle, out_dir: Path | None = None, root: Path = REGIONS_ROOT,
               data_root: Path = DATA_ROOT, lock=None, log=print, compare: tuple | None = None,
               model_label: str | None = None) -> dict:
    """Run the whole pipeline for one prepared region; writes GeoTIFFs + summary.json to out_dir.

    `loaded_e1` = the radar model, as src.radar_model.load_radar() or src.predict.load_runs(...) returns it; `bundle` =
    src.susceptibility.load_saved_model(). Returns the summary plus the arrays the website draws
    (under "arrays": not JSON, not written to summary.json).
    `compare` = (bundle, label): a second susceptibility model scored on the same flood (for a region with a
    history model, the general model); `model_label` names the main one.
    """
    timings: dict[str, float] = {}
    t_all = time.perf_counter()

    def tick(stage, t0):
        timings[stage] = time.perf_counter() - t0
        log(f"{stage:12s} {timings[stage]:6.2f} s")

    region = get_region(name, root)
    out_dir = Path(out_dir) if out_dir else CACHE_ROOT / name
    out_dir.mkdir(parents=True, exist_ok=True)
    warnings: list[str] = []

    # 1. validate
    t0 = time.perf_counter()
    files = region_files(region, root, data_root)
    p_flood = validate_s1(files["s1_flood"])
    if files["s1_before"] is not None:
        p_before = validate_s1(files["s1_before"])
        _check_same_grid(p_flood, p_before, files["s1_flood"], files["s1_before"])
    terrain, t_names, p_terrain = validate_terrain(files["terrain"])
    shape30, transform30 = grid30(p_flood)
    shape10 = (shape30[0] * FACTOR, shape30[1] * FACTOR)
    crs = p_flood["crs"]
    transform10 = p_flood["transform"]
    tick("validate", t0)

    # 2. resample the landscape stack (30 m) and permanent water (10 m) onto the S1 grid
    t0 = time.perf_counter()
    terrain_on_grid = not _same_grid(p_terrain, shape30, transform30, crs)
    terrain = resample(terrain, p_terrain, shape30, transform30, crs, Resampling.bilinear)
    if files["jrc"] is not None:
        with rasterio.open(files["jrc"]) as src:
            if src.count != 1:
                raise ValueError(f"{files['jrc'].name}: expected 1 band (1 = permanent water), got {src.count}")
            jrc_raw, p_jrc = src.read(1).astype(np.float32)[None], src.profile.copy()
        jrc_resampled = not _same_grid(p_jrc, shape10, transform10, crs)
        jrc = resample(jrc_raw, p_jrc, shape10, transform10, crs, Resampling.nearest)[0]
        permanent = (np.nan_to_num(jrc, nan=0.0) >= 0.5).astype(np.uint8)
        jrc_source = "JRC GSW permanent water (seasonality = 12 months)"
        jrc_estimate = False
    else:
        occ = terrain[t_names.index("occurrence")]
        permanent = upsample((np.nan_to_num(occ, nan=0.0) >= JRC_OCCURRENCE_MIN).astype(np.uint8))
        jrc_source = f"estimate: JRC occurrence >= {JRC_OCCURRENCE_MIN:g}% (no JRC file)"
        jrc_estimate, jrc_resampled = True, False
        warnings.append("Permanent water is an estimate from the occurrence layer (no JRC file for this region).")
    hand10 = upsample(np.nan_to_num(terrain[t_names.index("hand")], nan=0.0, neginf=0.0, posinf=0.0))
    tick("resample", t0)

    # 3. radar water
    t0 = time.perf_counter()
    water = _crop(water_mask(loaded_e1, files["s1_flood"], lock=lock), shape10)
    tick("water_flood", t0)
    before = None
    if files["s1_before"] is not None:
        t0 = time.perf_counter()
        before = _crop(water_mask(loaded_e1, files["s1_before"], lock=lock), shape10)
        tick("water_before", t0)
    else:
        warnings.append("No pre-flood radar scene: new water = water − permanent water, so flooded rice fields, "
                        "fish ponds and seasonal ponding count as flood.")

    # 4.-5. new flood water, then the HAND filter
    t0 = time.perf_counter()
    nodata = water == MASK_NODATA
    if before is not None:
        nodata |= before == MASK_NODATA
    wet = (water == 1) & ~nodata
    already = permanent == 1
    if before is not None:
        already = already | (before == 1)
    new = wet & ~already
    high = hand10 > HAND_MAX_M
    new_hand = new & ~high
    flood = np.where(nodata, MASK_NODATA, new_hand.astype(np.uint8)).astype(np.uint8)
    t10 = transform10
    areas = {
        "valid_km2": area_km2(~nodata, t10, crs),
        "water_km2": area_km2(wet, t10, crs),
        "permanent_water_km2": area_km2(wet & (permanent == 1), t10, crs),
        "water_before_km2": area_km2((before == 1) & ~nodata, t10, crs) if before is not None else None,
        "new_water_km2": area_km2(new, t10, crs),                   # before the HAND filter
        "new_water_hand_km2": area_km2(new_hand, t10, crs),         # after the HAND filter (the flood map)
        "removed_by_hand_km2": area_km2(new & high, t10, crs),
    }
    tick("flood_map", t0)

    # 6. susceptibility from the landscape alone
    t0 = time.perf_counter()
    from src.susceptibility import predict_susceptibility

    feats, f_names, valid30 = derive_features(terrain, t_names)
    sus = predict_susceptibility(bundle, feats, f_names, valid30)
    perm30 = coarsen(permanent.astype(np.float32)) >= 0.5
    open_water30 = np.nan_to_num(terrain[t_names.index("wc_80")], nan=0.0) >= OPEN_WATER_SHARE
    land30 = valid30 & ~perm30 & ~open_water30          # the cells that are ranked and can be in the zone
    ranks = {k: rank_within(sus[k], land30) for k in SUS_MODELS}
    zones = {k: top_zone(ranks[k]) for k in ranks}
    train_area = TRAIN_AREA_NAMES.get(bundle["meta"].get("train_event"), str(bundle["meta"].get("train_event")).title())
    for feat, rep in sus["clip"].items():
        if rep["outside_frac"] > OUT_OF_RANGE_WARN:
            lo, hi = rep["range"]
            warnings.append(f"{rep['outside_frac']:.0%} of the cells have {feat} outside {train_area}'s range "
                            f"({lo:.0f}–{hi:.0f}); it was clipped, so treat the risk map with extra caution.")
    tick("susceptibility", t0)

    # 7. score against the radar flood map (30 m labels, as in src.susceptibility)
    t0 = time.perf_counter()
    base = before if before is not None else np.where(nodata, MASK_NODATA, 0).astype(np.uint8)
    y = flood_labels(base, [flood], permanent)
    y[~valid30] = -1
    scores = compare_out = None
    if (y == 1).any() and (y == 0).any():
        scores = {k: score_map(sus[k], y, valid30) for k in SUS_MODELS}
        if compare is not None:
            c_bundle, c_label = compare
            sus_c = predict_susceptibility(c_bundle, feats, f_names, valid30)
            compare_out = {"label": c_label, "train_event": c_bundle["meta"].get("train_event"),
                           "scores": {k: score_map(sus_c[k], y, valid30) for k in SUS_MODELS}}
    else:
        warnings.append("No flooded cells in the radar map, so the risk maps can't be scored here.")
    t30 = transform30
    zone_km2 = {k: area_km2(zones[k], t30, crs) for k in zones}
    tick("score", t0)

    # outputs
    t0 = time.perf_counter()
    prof10 = {"crs": crs, "transform": t10, "width": shape10[1], "height": shape10[0]}
    prof30 = {"crs": crs, "transform": t30, "width": shape30[1], "height": shape30[0]}
    written = {
        "water": write_mask(out_dir / f"{name}_water.tif", water, prof10),
        "flood": write_mask(out_dir / f"{name}_new_flood_water.tif", flood, prof10),
    }
    for k in SUS_MODELS:
        written[f"risk_rank_{k}"] = write_mask(out_dir / f"{name}_risk_rank_{k}.tif", ranks[k], prof30,
                                               dtype="float32", nodata=np.nan)
        written[f"zone_{k}"] = write_mask(out_dir / f"{name}_top{int(TOP_FRAC * 100)}_zone_{k}.tif",
                                          zones[k].astype(np.uint8), prof30, nodata=None)
    tick("write", t0)
    timings["total"] = time.perf_counter() - t_all

    meta = bundle["meta"]
    summary = {
        "region": name, "title": region.get("title", name), "region_meta": {k: v for k, v in region.items() if k != "files"},
        "shape_10m": list(shape10), "shape_30m": list(shape30), "crs": str(crs),
        "terrain_resampled": terrain_on_grid, "jrc_resampled": jrc_resampled,
        "permanent_water_source": jrc_source, "permanent_water_estimate": jrc_estimate,
        "has_before": before is not None, "hand_max_m": HAND_MAX_M, "areas_km2": areas,
        "top_frac": TOP_FRAC, "zone_km2": zone_km2, "main_map": MAIN_MAP,
        "land_km2": area_km2(land30, t30, crs),
        "open_water_not_ranked_km2": area_km2(valid30 & (perm30 | open_water30), t30, crs),
        "scores": scores, "compare": compare_out,
        "label_counts": {"flooded": int((y == 1).sum()), "dry": int((y == 0).sum())},
        "clip": sus["clip"], "warnings": warnings, "timings_s": timings,
        "e1": {"exp": loaded_e1[1]["name"], "n_models": len(loaded_e1[0]), "device": str(loaded_e1[2])},
        "susceptibility_model": {"variant": meta["variant"], "train_event": meta["train_event"],
                                 "ensemble_cnn_weight": ENSEMBLE_CNN_WEIGHT,
                                 "train_wave": meta["train_wave"], "cnn_seeds": meta["cnn"]["seeds"],
                                 "features": meta["features"], "created": meta["created"],
                                 "label": model_label, "history": model_label is not None},
        "files": {k: p.name for k, p in written.items()},
    }
    (out_dir / "summary.json").write_text(json.dumps(summary, indent=1), encoding="utf-8")
    summary["arrays"] = {"water": water, "flood": flood, "permanent": permanent, "before": before,
                         "removed_hand": new & high, "s1_flood": files["s1_flood"],
                         **{f"rank_{k}": ranks[k] for k in SUS_MODELS}, **{f"zone_{k}": zones[k] for k in SUS_MODELS}}
    return summary


def main() -> None:
    ap = argparse.ArgumentParser(description="Flood map + flood susceptibility for a prepared region.")
    ap.add_argument("--region", required=True, help="a folder name under data/regions/")
    ap.add_argument("--out", type=Path, default=None, help="default outputs/regions/<region>")
    ap.add_argument("--device", default=None)
    args = ap.parse_args()
    import torch

    from src.predict import load_runs
    from src.susceptibility import load_saved_model

    device = torch.device(args.device) if args.device else None
    loaded = load_runs([REPO / "outputs" / f"e1_unet_s1_s{s}" for s in (42, 0, 1)], device)
    bundle = load_saved_model(device=loaded[2])
    h = history_model(get_region(args.region))
    if h:   # the region's own history model is the main model; the general model is scored beside it
        s = run_region(args.region, loaded, load_saved_model(h["dir"], loaded[2]), args.out,
                       compare=(bundle, h["compare_label"]), model_label=h["label"])
    else:
        s = run_region(args.region, loaded, bundle, args.out, model_label=get_region(args.region).get("main_label"))
    s.pop("arrays")
    print(json.dumps({k: s[k] for k in ("areas_km2", "zone_km2", "scores", "compare", "warnings", "timings_s")}, indent=1))


if __name__ == "__main__":
    main()
