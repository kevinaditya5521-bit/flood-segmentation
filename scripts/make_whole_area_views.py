"""Whole-area views for the three upload examples (Pakai citramu sendiri -> "See the whole area").

    python scripts/make_whole_area_views.py      # -> app/static/assets/whole_area.json + assets/whole_area/*.png

Three tabs, one water colour, for the same full box as Case studies and Test a new area:
- "Before": all E1 water of the pre-flood scene in blue #2F65A3.
- "During (all water)": all E1 water of the flood scene in the same blue.
- "New flood water": water already there before (or sea) in that blue at 25% opacity, and new flood
  water in brick #C8553D. Receded water (wet before, dry during) is a separate transparent overlay that
  the page shows only when "Show receded water" is ticked.

Maps come from existing E1 masks and the case studies' change maps. The one exception is Cirebon's full-box
mask for 25 Dec 2024, which was never saved: the first run makes it with E1 (3 seeds, 512 px tiles, 64 px
overlap, the same as app.build_region_case) and stores it in outputs/regions/cirebon/. Cirebon's change map
is then rebuilt with app.build_region_case.change_from_masks, the rule behind its case-study km².
All km² are checked against the case-study JSON.
"""

from __future__ import annotations

import json
import math
import sys
from pathlib import Path

import numpy as np
import rasterio
from PIL import Image, ImageDraw

REPO = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO))

from app.build_assets import ASSETS, LAYER_PX, _write_png  # noqa: E402
from app.render import thin  # noqa: E402
from src.predict import MASK_NODATA, area_km2  # noqa: E402

SAMPLES = REPO / "app" / "samples"
OUT = ASSETS / "whole_area"
LOC_PX = 360
IND = REPO / "outputs" / "indonesia" / "demak_2024"
REG = REPO / "outputs" / "regions" / "cirebon"
DREG = REPO / "data" / "regions" / "cirebon"

BLUE = np.array([0x2F, 0x65, 0xA3], np.float32)
BRICK = np.array([0xC8, 0x55, 0x3D], np.float32)
RECEDED = np.array([0xED, 0xA1, 0x00], np.float32)     # the case studies' receded colour (--receded)
DRY = np.array([0xF2, 0xEF, 0xE6], np.float32)         # the case studies' dry colour (--dry)
NODATA = np.array([0x9E, 0x9E, 0x9E], np.float32)
DIM = 0.25
BLUE_DIM = (DIM * BLUE + (1 - DIM) * DRY).round()       # #2F65A3 at 25% opacity over the dry colour

VIEWS = [
    {"sample": "demak_2024_09feb_s1_crop.tif", "event": "demak_2024", "phase": "during", "change": "change_wave1",
     "region": "demak_2024_16mar", "region_note": "wave1_is_training",
     "before": IND / "demak_2024_before_e1_s1_mask.tif", "during": IND / "demak_2024_during_e1_s1_mask.tif",
     "change_tif": IND / "demak_2024_wave1_change.tif"},
    {"sample": "cirebon_2025_01_s1_crop.tif", "event": "cirebon_2025", "phase": "jan", "change": "change_january",
     "region": "cirebon", "region_note": None,
     "before": REG / "cirebon_before_water_e1.tif", "during": REG / "cirebon_water_e1.tif",
     "change_tif": None, "before_s1": DREG / "cirebon_before_s1.tif"},
    {"sample": "kalsel_2021_21jan_s1_crop.tif", "event": "kalsel_2021", "phase": "during", "change": "change_flood",
     "region": "kalsel_2021", "region_note": None,
     "before": REPO / "outputs" / "kalsel_2021" / "kalsel_2021_before_e1_s1_mask.tif",
     "during": REPO / "outputs" / "kalsel_2021" / "kalsel_2021_during_e1_s1_mask.tif",
     "change_tif": REPO / "outputs" / "kalsel_2021" / "kalsel_2021_flood_change.tif"},
]


def side_km(bounds) -> tuple[float, float]:
    """Width and height in km of a lon/lat box (spherical, at the box's mid latitude)."""
    left, bottom, right, top = bounds
    lat = math.radians((bottom + top) / 2)
    return (right - left) * 111.32 * math.cos(lat), (top - bottom) * 110.57


def read(path: Path):
    with rasterio.open(path) as src:
        return src.read(1), src.transform, src.crs, src.profile


def make_cirebon_before(v: dict) -> None:
    """E1 once, offline, on the 25 Dec 2024 scene (same seeds and tiling as app.build_region_case)."""
    import torch  # noqa: F401

    from src import region as rg
    from src.predict import load_runs

    e1 = load_runs([REPO / "outputs" / f"e1_unet_s1_s{s}" for s in (42, 0, 1)], None)
    m = rg.water_mask(e1, v["before_s1"])
    _, _, _, prof = read(v["during"])
    prof.update(dtype="uint8", count=1, nodata=MASK_NODATA, compress="deflate")
    with rasterio.open(v["before"], "w", **prof) as dst:
        dst.write(m, 1)
    print("wrote", v["before"].relative_to(REPO))


def cirebon_change(before: np.ndarray, during: np.ndarray) -> np.ndarray:
    from app.build_region_case import change_from_masks
    from src import region as rg

    with rasterio.open(DREG / "cirebon_jrc.tif") as src:
        permanent = (src.read(1) >= 1).astype(np.uint8)
    terrain, names, _ = rg.validate_terrain(DREG / "cirebon_terrain30m.tif")
    hand10 = rg.upsample(np.nan_to_num(terrain[names.index("hand")], nan=0.0, neginf=0.0, posinf=0.0))
    return change_from_masks(before, during, permanent, hand10)


def flat(mask: np.ndarray) -> np.ndarray:
    """All water one blue, dry cream, NoData grey."""
    rgb = np.empty(mask.shape + (3,), np.float32)
    rgb[:] = DRY
    rgb[mask == 1] = BLUE
    rgb[mask == MASK_NODATA] = NODATA
    return rgb.astype(np.uint8)


def new_map(change: np.ndarray) -> np.ndarray:
    """Already water / sea in dim blue, new flood water in brick; receded drawn as dry (it has its own overlay)."""
    rgb = np.empty(change.shape + (3,), np.float32)
    rgb[:] = DRY
    rgb[change == 1] = BLUE_DIM
    rgb[change == 2] = BRICK
    rgb[change == MASK_NODATA] = NODATA
    return rgb.astype(np.uint8)


def receded_overlay(change: np.ndarray) -> np.ndarray:
    rgba = np.zeros(change.shape + (4,), np.uint8)
    rgba[change == 3, :3] = RECEDED.astype(np.uint8)
    rgba[change == 3, 3] = 255
    return rgba


def build(v: dict) -> dict:
    ev = json.loads((ASSETS / f"{v['event']}.json").read_text(encoding="utf-8"))
    bbox = ev["bbox"]
    if not v["before"].exists() and v.get("before_s1"):
        make_cirebon_before(v)
    before, _, _, _ = read(v["before"])
    during, transform, crs, prof = read(v["during"])
    b = rasterio.transform.array_bounds(*during.shape, transform)
    assert all(abs(x - y) < 1e-3 for x, y in zip(bbox, b)), (v["event"], bbox, b)
    change = read(v["change_tif"])[0] if v["change_tif"] else cirebon_change(before, during)

    ch = next(c for c in ev["changes"] if c["id"] == v["change"])
    km = {"before": area_km2(before == 1, transform, crs), "during": area_km2(during == 1, transform, crs),
          "new": area_km2(change == 2, transform, crs), "already": area_km2(change == 1, transform, crs),
          "receded": area_km2(change == 3, transform, crs)}
    for k, case in (("new", "new flood water"), ("already", "permanent / already water"), ("receded", "water receded")):
        assert abs(km[k] - ch["areas_km2"][case]) < 0.5, (v["event"], k, km[k], ch["areas_km2"][case])
    rows = {r["phase"]: r for r in ev["water_table"]}
    for k, ph in (("before", ch["from"]), ("during", v["phase"])):
        if rows[ph].get("water_km2") is not None:
            assert abs(km[k] - rows[ph]["water_km2"]) < 0.5, (v["event"], k, km[k], rows[ph]["water_km2"])
            km[k] = rows[ph]["water_km2"]        # show the case study's own number
    km["new"], km["already"], km["receded"] = (ch["areas_km2"][c] for c in
                                               ("new flood water", "permanent / already water", "water receded"))

    OUT.mkdir(parents=True, exist_ok=True)
    stem = v["event"]
    for old in OUT.glob(f"{stem}_all_water.png"):    # earlier one-tab version
        old.unlink()
    _write_png(OUT / f"{stem}_before.png", thin(flat(before), LAYER_PX))
    _write_png(OUT / f"{stem}_during.png", thin(flat(during), LAYER_PX))
    _write_png(OUT / f"{stem}_new.png", thin(new_map(change), LAYER_PX))
    Image.fromarray(thin(receded_overlay(change), LAYER_PX), "RGBA").save(OUT / f"{stem}_receded.png", optimize=True)

    # locator: the new-flood map, shrunk, with the crop's box in red
    with rasterio.open(SAMPLES / v["sample"]) as src:
        cb, crop_px = src.bounds, src.shape
    W, H = bbox[2] - bbox[0], bbox[3] - bbox[1]
    img = Image.open(OUT / f"{stem}_new.png").convert("RGB").resize((LOC_PX, LOC_PX), Image.BILINEAR)
    x0, x1 = (cb.left - bbox[0]) / W * LOC_PX, (cb.right - bbox[0]) / W * LOC_PX
    y0, y1 = (bbox[3] - cb.top) / H * LOC_PX, (bbox[3] - cb.bottom) / H * LOC_PX
    d = ImageDraw.Draw(img)
    d.rectangle([x0 - 1, y0 - 1, x1 + 1, y1 + 1], outline=(255, 255, 255), width=5)
    d.rectangle([x0, y0, x1, y1], outline=(214, 31, 31), width=3)
    img.save(OUT / f"{stem}_locator.png", optimize=True)

    box_w, box_h = side_km(bbox)
    crop_w, crop_h = side_km((cb.left, cb.bottom, cb.right, cb.top))
    sar = {t: next((l["file"] for l in ev["layers"] if l["id"] == f"sar_{ph}"), None)
           for t, ph in (("before", ch["from"]), ("during", v["phase"]))}
    if sar["before"] is None:    # Demak's case study has no radar layer for 28 Jan: make it from the scene, as build_assets does
        from app.build_assets import _write_jpg
        from app.render import sar_grey
        from src.viz.maps import read_sar_db
        s1 = REPO / "data" / "indonesia" / v["event"] / f"{v['event']}_{ch['from']}_s1.tif"
        if s1.exists():
            vh, _ = read_sar_db(s1, "VH")
            _write_jpg(OUT / f"{stem}_radar_before.jpg", sar_grey(thin(vh, LAYER_PX)))
            sar["before"] = f"assets/whole_area/{stem}_radar_before.jpg"
    return {
        "sample": v["sample"], "event": v["event"], "phase": v["phase"],
        "date": rows[v["phase"]]["date"], "before_date": rows[ch["from"]]["date"],
        "bbox": bbox, "crop_bounds": [round(x, 5) for x in (cb.left, cb.bottom, cb.right, cb.top)],
        "crop_px": list(crop_px), "box_px": list(during.shape),
        "box_km": [round(box_w, 1), round(box_h, 1)], "crop_km": [round(crop_w, 1), round(crop_h, 1)],
        "crop_share_of_box": round(crop_w * crop_h / (box_w * box_h), 4),
        "images": {"radar_before": sar["before"], "radar": sar["during"],
                   "before": f"assets/whole_area/{stem}_before.png", "during": f"assets/whole_area/{stem}_during.png",
                   "new": f"assets/whole_area/{stem}_new.png", "receded": f"assets/whole_area/{stem}_receded.png",
                   "locator": f"assets/whole_area/{stem}_locator.png", "case_change": ch["file"]},
        "before_water_km2": km["before"], "all_water_km2": km["during"], "new_flood_km2": km["new"],
        "already_water_km2": km["already"], "receded_km2": km["receded"],
        "colors": {"water": "#2F65A3", "already": "#%02X%02X%02X" % tuple(int(x) for x in BLUE_DIM),
                   "new": "#C8553D", "receded": "#EDA100", "dry": "#F2EFE6", "nodata": "#9E9E9E"},
        "region": v["region"], "region_note": v["region_note"],
        "mask_source": {k: str(v[k].relative_to(REPO)).replace("\\", "/") for k in ("before", "during")},
    }


def main() -> None:
    views = []
    for v in VIEWS:
        try:
            views.append(build(v))
            x = views[-1]
            print(f"{x['event']:13s} before {x['before_water_km2']:7.1f}  during {x['all_water_km2']:7.1f}  "
                  f"new {x['new_flood_km2']:6.1f}  receded {x['receded_km2']:5.1f} km2")
        except (FileNotFoundError, StopIteration) as e:
            print(f"skipped {v['event']}: {e}")
    (ASSETS / "whole_area.json").write_text(json.dumps(views, indent=1, ensure_ascii=False) + "\n", encoding="utf-8")


if __name__ == "__main__":
    main()
