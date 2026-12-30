"""Flood events ("Daftar kejadian banjir"): change maps that link Water detection to Flood-prone areas.

An event is a 10 m change map from the radar model (src.predict.CHANGE_CLASSES: 0 dry, 1 water already there, 2 new flood water,
3 receded, 255 NoData) with a title and the two radar dates. Two kinds:

* **built-in** (read only): change maps already computed by the case studies and the "Test a new area" pipeline
  (BUILTIN below; nothing is recomputed);
* **user events**: made on the website from a radar pair (run_pair), saved in data/kejadian/<id>/ as meta.json +
  change.tif. The raw radar is never kept.

run_pair is the case-study pipeline on two uploaded Sentinel-1 scenes: the U-Net of src.radar_model (3 seeds,
512 px tiles with 64 px overlap) on each scene, then src.predict.change_classes with JRC permanent water and the
HAND > 15 m filter of src.region, when a prepared area (data/regions/*) covers the same grid; otherwise without
them, with a note. An event's change map feeds src.own_area (training or test labels) exactly like an upload.
"""

from __future__ import annotations

import json
import re
import shutil
import time
import uuid
from functools import lru_cache
from pathlib import Path

import numpy as np
import rasterio
from rasterio.transform import array_bounds
from rasterio.warp import Resampling

from src.own_area import EXAMPLES, InputError, note
from src.predict import MASK_NODATA, area_km2, change_classes, write_mask

REPO = Path(__file__).resolve().parents[1]
WEB_UNET = REPO / "outputs" / "web_unet"     # case-study maps of the website's U-Net
EVENTS_ROOT = REPO / "data" / "kejadian"
PENDING = EVENTS_ROOT / "_pending"           # results of a radar pair before "Save to the event list"
S1_MAX_MB = 400
TITLE_MAX = 120
USER_ID = re.compile(r"^[0-9a-f]{12}$")
KEEP_PENDING = 6

# Built-in events: change maps already on disk. Demak wave 1 and South Kalimantan are the case-study maps
# (scripts/run_case_study.py --s1-exp unet_radar: U-Net, JRC); the others come from the "Test a new area" pipeline
# (U-Net, JRC, HAND filter), written by scripts/make_own_area_examples.py.
BUILTIN = [
    {"id": "demak_w1", "title": "Demak flood wave 1 · Feb 2024", "before_date": "2024-01-28", "during_date": "2024-02-09",
     "change": WEB_UNET / "demak_2024" / "demak_2024_wave1_change.tif", "region": "demak_2024",
     "wa_sample": "demak_2024_09feb_s1_crop.tif"},
    {"id": "demak_w2_16mar", "title": "Demak flood wave 2 · 16 Mar 2024", "before_date": "2024-01-28",
     "during_date": "2024-03-16", "change": EXAMPLES / "demak_16mar_change_unet_10m.tif", "region": "demak_2024_16mar"},
    {"id": "cirebon_2025_01", "title": "Cirebon flood · Jan 2025", "before_date": "2024-12-25", "during_date": "2025-01-18",
     "change": EXAMPLES / "cirebon_flood_change_unet_10m.tif", "region": "cirebon", "wa_sample": "cirebon_2025_01_s1_crop.tif"},
    {"id": "kalsel_2021_01", "title": "South Kalimantan flood · Jan 2021", "before_date": "2021-01-09",
     "during_date": "2021-01-21", "change": WEB_UNET / "kalsel_2021" / "kalsel_2021_flood_change.tif",
     "region": "kalsel_2021", "wa_sample": "kalsel_2021_21jan_s1_crop.tif"},
    {"id": "brebes_2024_02", "title": "Brebes flood · Feb 2024", "before_date": "2024-02-02", "during_date": "2024-02-26",
     "change": EXAMPLES / "brebes_flood_change_unet_10m.tif", "region": "brebes_2024_02"},
    {"id": "ngawi_2025_03", "title": "Ngawi/Madiun flood · Mar 2025", "before_date": "2025-03-14",
     "during_date": "2025-03-28", "change": EXAMPLES / "ngawi_flood_change_unet_10m.tif", "region": "ngawi_madiun_2025_03"},
]
# wa_sample: the event's "Real floods" card (app/static/assets/whole_area.json), shown as it is
BUILTIN_BY_ID = {e["id"]: e for e in BUILTIN}


# --------------------------------------------------------------------------- areas and bounds


def change_areas(change: np.ndarray, transform, crs) -> dict:
    """km² of water before (classes 1 and 3), water during (1 and 2) and new flood water (2)."""
    return {"before_km2": area_km2((change == 1) | (change == 3), transform, crs),
            "during_km2": area_km2((change == 1) | (change == 2), transform, crs),
            "new_km2": area_km2(change == 2, transform, crs),
            "valid_km2": area_km2(change != MASK_NODATA, transform, crs)}


def bounds_of(profile: dict) -> list[float]:
    """[W, S, E, N] of a raster profile."""
    return [float(x) for x in array_bounds(profile["height"], profile["width"], profile["transform"])]


def bounds_offset(a, b) -> float:
    """Largest edge difference between two [W, S, E, N] boxes (degrees)."""
    return max(abs(x - y) for x, y in zip(a, b))


def matches(bounds_a, bounds_b, cell: float) -> bool:
    """Same area within one cell (the rule of src.own_area.validate_change)."""
    return bounds_offset(bounds_a, bounds_b) <= cell + 1e-9


@lru_cache(maxsize=64)
def _change_info(path: str, mtime_ns: int) -> dict:
    with rasterio.open(path) as src:
        c = src.read(1)
        prof = src.profile.copy()
    return {"bounds": bounds_of(prof), "crs": prof["crs"].to_string(), "res_deg": abs(prof["transform"].a),
            "shape": [prof["height"], prof["width"]], "areas": change_areas(c, prof["transform"], prof["crs"])}


def change_info(path: Path) -> dict:
    p = Path(path)
    return _change_info(str(p), p.stat().st_mtime_ns)


# --------------------------------------------------------------------------- the list


def _public(meta: dict, builtin: bool) -> dict:
    keys = ("id", "title", "before_date", "during_date", "bounds", "crs", "res_deg", "areas", "created", "notes",
            "wa_sample", "permanent_water", "hand_filter")
    return {k: meta.get(k) for k in keys} | {"builtin": builtin}


def list_events(root: Path | None = None) -> list[dict]:
    """Built-in events whose change map is on disk, then the user's events (newest first)."""
    root = Path(root or EVENTS_ROOT)
    out = []
    for e in BUILTIN:
        if Path(e["change"]).exists():
            out.append(_public({**e, **change_info(e["change"])}, True))
    user = []
    for d in root.glob("*/meta.json") if root.exists() else []:
        if not USER_ID.match(d.parent.name) or not (d.parent / "change.tif").exists():
            continue
        try:
            meta = json.loads(d.read_text(encoding="utf-8"))
        except (OSError, json.JSONDecodeError):
            continue
        user.append(_public(meta | {"id": d.parent.name}, False))
    user.sort(key=lambda m: m.get("created") or "", reverse=True)
    return out + user


def event_change(event_id: str, root: Path | None = None) -> Path:
    """The change map of an event; the id is looked up, never used as a free path."""
    if event_id in BUILTIN_BY_ID:
        p = Path(BUILTIN_BY_ID[event_id]["change"])
    elif USER_ID.match(event_id or ""):
        p = Path(root or EVENTS_ROOT) / event_id / "change.tif"
    else:
        raise KeyError(event_id)
    if not p.exists():
        raise KeyError(event_id)
    return p


def get_event(event_id: str, root: Path | None = None) -> dict:
    for e in list_events(root):
        if e["id"] == event_id:
            return e
    raise KeyError(event_id)


def check_title(title: str) -> str:
    t = " ".join((title or "").split())
    if not t:
        raise InputError("title_missing", "give the event a title, e.g. 'Demak flood wave 1 · Feb 2024'")
    if len(t) > TITLE_MAX:
        raise InputError("title_long", f"the title is longer than {TITLE_MAX} characters", max=TITLE_MAX)
    return t


def check_dates(before: str, during: str) -> tuple[str, str]:
    for d, what in ((before, "before"), (during, "during")):
        if not re.match(r"^\d{4}-\d{2}-\d{2}$", d or ""):
            raise InputError("date_missing", f"the {what} date is missing", which=what)
    if before >= during:
        raise InputError("date_order", "the date before the flood must be earlier than the flood date")
    return before, during


def save_event(pending_id: str, title: str, before_date: str, during_date: str, root: Path | None = None) -> dict:
    """Move a radar-pair result from the pending folder into the event list."""
    root = Path(root or EVENTS_ROOT)
    if not USER_ID.match(pending_id or ""):
        raise KeyError(pending_id)
    src = root / "_pending" / pending_id
    if not (src / "change.tif").exists():
        raise KeyError(pending_id)
    title = check_title(title)
    before_date, during_date = check_dates(before_date, during_date)
    info = json.loads((src / "info.json").read_text(encoding="utf-8"))
    dst = root / pending_id
    dst.mkdir(parents=True, exist_ok=True)
    shutil.move(str(src / "change.tif"), dst / "change.tif")
    if (src / "view").exists():                     # the tab pictures (small PNG/JPEG previews, not the radar data)
        shutil.move(str(src / "view"), dst / "view")
    meta = {"title": title, "before_date": before_date, "during_date": during_date, "bounds": info["bounds"],
            "crs": info["crs"], "res_deg": info["res_deg"], "areas": info["areas"], "notes": info.get("notes", []),
            "permanent_water": info.get("permanent_water"), "hand_filter": info.get("hand_filter"),
            "created": time.strftime("%Y-%m-%dT%H:%M:%S")}
    (dst / "meta.json").write_text(json.dumps(meta, indent=1), encoding="utf-8")
    shutil.rmtree(src, ignore_errors=True)
    return _public(meta | {"id": pending_id}, False)


def delete_event(event_id: str, root: Path | None = None) -> None:
    """Delete a user event (built-in events are read only)."""
    if event_id in BUILTIN_BY_ID:
        raise PermissionError("built-in events can't be deleted")
    if not USER_ID.match(event_id or ""):
        raise KeyError(event_id)
    d = Path(root or EVENTS_ROOT) / event_id
    if not (d / "meta.json").exists():
        raise KeyError(event_id)
    shutil.rmtree(d)


# --------------------------------------------------------------------------- a radar pair -> change map


def validate_pair(before_path, during_path) -> tuple[dict, dict]:
    """Both scenes: 2 bands (VV, VH in dB), a CRS, the same CRS and pixel size, the same area within 1 pixel."""
    profs = []
    for p, what in ((before_path, "radar before"), (during_path, "radar during")):
        mb = Path(p).stat().st_size / 1e6
        if mb > S1_MAX_MB:
            raise InputError("size", f"{what}: the file is {mb:.0f} MB; the limit is {S1_MAX_MB} MB", what=what,
                             mb=round(mb), max=S1_MAX_MB)
        try:
            src = rasterio.open(p)
        except rasterio.errors.RasterioIOError:
            raise InputError("unreadable", f"{what}: not a readable GeoTIFF", what=what) from None
        with src:
            if src.count != 2:
                raise InputError("s1_bands", f"{what}: {src.count} bands, expected 2 (VV, VH in dB)", what=what,
                                 n=src.count)
            if src.crs is None:
                raise InputError("no_crs_any", f"{what}: the file has no CRS", what=what)
            a = src.read(2, out_shape=(min(src.height, 256), min(src.width, 256)))
            prof = src.profile.copy()
        fin = a[np.isfinite(a)]
        if fin.size and (np.nanmedian(fin) > 5 or np.nanmedian(fin) < -60):
            raise InputError("s1_db", f"{what}: VH has a median of {np.nanmedian(fin):.2f}; expected decibels "
                             "(about -30 to 0 dB)", what=what, median=round(float(np.nanmedian(fin)), 2))
        if min(prof["height"], prof["width"]) < 64:
            raise InputError("small", f"{what}: {prof['width']}×{prof['height']} pixels is too small (at least 64 × 64)",
                             what=what, w=prof["width"], h=prof["height"])
        profs.append(prof)
    pb, pd = profs
    if pb["crs"] != pd["crs"]:
        raise InputError("pair_crs", f"the two scenes have different CRS ({pb['crs']} and {pd['crs']})",
                         a=pb["crs"].to_string(), b=pd["crs"].to_string())
    rb, rd = abs(pb["transform"].a), abs(pd["transform"].a)
    if abs(rb - rd) > 0.01 * rb or abs(abs(pb["transform"].e) - abs(pd["transform"].e)) > 0.01 * rb:
        raise InputError("pair_res", "the two scenes have different pixel sizes; export both at 10 m on the same grid")
    off = bounds_offset(bounds_of(pb), bounds_of(pd)) / rb
    if off > 1 + 1e-6:
        raise InputError("pair_area", f"the two scenes cover different areas (edges differ by up to {off:.1f} pixels; "
                         "at most 1 is allowed)", px=round(off, 1))
    return pb, pd


def _covering_region(profile: dict) -> dict | None:
    """A prepared area (data/regions/*/region.json) whose radar grid has the same area (within 1 pixel)."""
    from src import region as rg

    b, res = bounds_of(profile), abs(profile["transform"].a)
    for name, meta in rg.list_regions(rg.REGIONS_ROOT).items():
        try:
            files = rg.region_files(meta | {"name": name})
        except (ValueError, FileNotFoundError, KeyError):
            continue
        with rasterio.open(files["s1_flood"]) as src:
            if src.crs != profile["crs"] or abs(abs(src.transform.a) - res) > 0.01 * res:
                continue
            if bounds_offset(bounds_of(src.profile), b) > res + 1e-9:
                continue
        return {"name": name, "jrc": files.get("jrc"), "terrain": files["terrain"]}
    return None


def run_pair(before_path, during_path, loaded_e1, out_dir: Path, progress=None, lock=None) -> dict:
    """The radar model on both scenes, then the change map (JRC + HAND filter when a prepared area covers the grid).

    Writes out_dir/change.tif and info.json; returns the summary and the arrays for the pictures."""
    from src import region as rg

    t: dict[str, float] = {}
    step = (lambda s, d=0, n=1: progress(s, d, n)) if progress else (lambda *a: None)
    t0 = time.perf_counter()
    step("validate")
    pb, pd = validate_pair(before_path, during_path)
    shape = (pb["height"], pb["width"])
    t["validate"] = time.perf_counter() - t0
    t0 = time.perf_counter()
    step("water_before")
    before = rg.water_mask(loaded_e1, before_path, lock=lock)
    t["water_before"] = time.perf_counter() - t0
    t0 = time.perf_counter()
    step("water_during")
    during = rg.water_mask(loaded_e1, during_path, lock=lock)
    if not rg._same_grid(pd, shape, pb["transform"], pb["crs"]):   # within 1 px: put it on the before grid
        d = rg.resample(np.where(during == MASK_NODATA, np.nan, during).astype(np.float32)[None], pd, shape,
                        pb["transform"], pb["crs"], Resampling.nearest)[0]
        during = np.where(np.isfinite(d), d, MASK_NODATA).astype(np.uint8)
    t["water_during"] = time.perf_counter() - t0
    t0 = time.perf_counter()
    step("change")
    notes, perm, hand_used, perm_src = [], None, False, None
    cover = _covering_region(pb)
    if cover is not None:
        if cover["jrc"] is not None:
            with rasterio.open(cover["jrc"]) as src:
                j, pj = src.read(1).astype(np.float32)[None], src.profile.copy()
            perm = (np.nan_to_num(rg.resample(j, pj, shape, pb["transform"], pb["crs"], Resampling.nearest)[0], nan=0.0)
                    >= 0.5).astype(np.uint8)
            perm_src = f"JRC GSW ({cover['name']})"
        terrain, names, pt = rg.validate_terrain(cover["terrain"])
        shape30, t30 = rg.grid30(pb)
        hand30 = rg.resample(terrain[[names.index("hand")]], pt, shape30, t30, pb["crs"], Resampling.bilinear)[0]
        hand10 = np.zeros(shape, np.float32)
        up = rg.upsample(np.nan_to_num(hand30, nan=0.0, neginf=0.0, posinf=0.0))
        hand10[:up.shape[0], :up.shape[1]] = up[:shape[0], :shape[1]]
        hand_used = True
    else:
        notes.append(note("no_aux", "No prepared area covers these scenes, so JRC permanent water and the HAND filter "
                          "were not applied: water that is always there may count as new, and so may hill shadow."))
    change = change_classes(before, during, perm)
    removed = 0.0
    if hand_used:
        high = (change == 2) & (hand10 > rg.HAND_MAX_M)
        removed = area_km2(high, pb["transform"], pb["crs"])
        change[high] = 0
    t["change"] = time.perf_counter() - t0
    out_dir = Path(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    write_mask(out_dir / "change.tif", change, {"crs": pb["crs"], "transform": pb["transform"], "width": shape[1],
                                                "height": shape[0]})
    info = {"bounds": bounds_of(pb), "crs": pb["crs"].to_string(), "res_deg": abs(pb["transform"].a),
            "areas": change_areas(change, pb["transform"], pb["crs"]) | {"removed_by_hand_km2": removed},
            "notes": notes, "permanent_water": perm_src, "hand_filter": hand_used,
            "covering_area": cover["name"] if cover else None, "timings_s": t | {"total": sum(t.values())}}
    (out_dir / "info.json").write_text(json.dumps(info, indent=1), encoding="utf-8")
    return {"summary": info, "arrays": {"change": change, "before": before, "during": during}}


# --------------------------------------------------------------------------- the "Real floods" view of an event


def wa_view(change: np.ndarray, transform, crs, before=None, during=None, vh_before=None, vh_during=None,
            max_px: int = 1400) -> tuple[dict, dict]:
    """The three tabs of the "Real floods" card (Before, During the flood, The flood) for one event.

    Returns (numbers, pictures as RGB/RGBA arrays). Without the water masks, before = classes 1 and 3 and
    during = classes 1 and 2 of the change map."""
    from app.render import BLUE_DIM, flat_water, new_flood_map, receded_overlay, sar_grey, thin

    nod = change == MASK_NODATA
    if before is None:
        before = np.where(nod, MASK_NODATA, ((change == 1) | (change == 3)).astype(np.uint8)).astype(np.uint8)
    if during is None:
        during = np.where(nod, MASK_NODATA, ((change == 1) | (change == 2)).astype(np.uint8)).astype(np.uint8)
    pics = {"before": flat_water(thin(before, max_px)), "during": flat_water(thin(during, max_px)),
            "new": new_flood_map(thin(change, max_px)), "receded": receded_overlay(thin(change, max_px))}
    if vh_during is not None:
        pics["radar"] = sar_grey(thin(vh_during, max_px))
    if vh_before is not None:
        pics["radar_before"] = sar_grey(thin(vh_before, max_px))
    h, w = change.shape
    b = array_bounds(h, w, transform)
    lat = np.radians((b[1] + b[3]) / 2)
    nums = {"before_water_km2": area_km2(before == 1, transform, crs), "all_water_km2": area_km2(during == 1, transform, crs),
            "new_flood_km2": area_km2(change == 2, transform, crs), "already_water_km2": area_km2(change == 1, transform, crs),
            "receded_km2": area_km2(change == 3, transform, crs), "box_px": [h, w],
            "box_km": [round((b[2] - b[0]) * 111.32 * np.cos(lat), 1), round((b[3] - b[1]) * 110.57, 1)],
            "colors": {"water": "#2F65A3", "already": "#%02X%02X%02X" % tuple(int(x) for x in BLUE_DIM), "new": "#C8553D",
                       "receded": "#EDA100", "dry": "#F2EFE6", "nodata": "#9E9E9E"}}
    return nums, pics


def save_view(out_dir: Path, nums: dict, pics: dict) -> None:
    """The tab pictures as small files (PNG maps, JPEG radar) + view.json, so a saved event can be shown again."""
    from PIL import Image

    d = Path(out_dir) / "view"
    d.mkdir(parents=True, exist_ok=True)
    files = {}
    for k, a in pics.items():
        name = f"{k}.jpg" if k.startswith("radar") else f"{k}.png"
        img = Image.fromarray(a[..., :3] if name.endswith(".jpg") else a)
        img.save(d / name, **({"quality": 85} if name.endswith(".jpg") else {"optimize": True}))
        files[k] = name
    (d / "view.json").write_text(json.dumps(nums | {"files": files}, indent=1), encoding="utf-8")


def load_view(event_dir: Path) -> tuple[dict, dict[str, Path]] | None:
    d = Path(event_dir) / "view"
    if not (d / "view.json").exists():
        return None
    v = json.loads((d / "view.json").read_text(encoding="utf-8"))
    return v, {k: d / f for k, f in v.pop("files").items() if (d / f).exists()}


def builtin_radar(event_id: str):
    """VH (dB) of a built-in event's two radar scenes, when its prepared area has them on disk."""
    from src import region as rg
    from src.viz.maps import read_sar_db

    e = BUILTIN_BY_ID[event_id]
    try:
        files = rg.region_files(rg.get_region(e["region"]) | {"name": e["region"]})
    except (KeyError, ValueError, FileNotFoundError):
        return None, None
    vh = lambda p: read_sar_db(p, "VH")[0] if p is not None and Path(p).exists() else None  # noqa: E731
    return vh(files.get("s1_before")), vh(files.get("s1_flood"))


def new_pending(root: Path | None = None) -> tuple[str, Path]:
    """A fresh pending folder; old ones beyond KEEP_PENDING are removed."""
    pend = Path(root or EVENTS_ROOT) / "_pending"
    pend.mkdir(parents=True, exist_ok=True)
    old = sorted((p for p in pend.iterdir() if p.is_dir()), key=lambda p: p.stat().st_mtime)
    for p in old[:max(0, len(old) - (KEEP_PENDING - 1))]:
        shutil.rmtree(p, ignore_errors=True)
    pid = uuid.uuid4().hex[:12]
    return pid, pend / pid
