"""Whole-area views for the three upload examples (Pakai citramu sendiri -> "See the whole area").

    python scripts/make_whole_area_views.py      # -> app/static/assets/whole_area.json + assets/whole_area/*.png

No model is run: every map comes from E1 masks that already exist for the full box of the case study
(the same box as "Test a new area").

- "All water" is drawn from the E1 mask for the flood date, every water pixel in one blue
  (app.render.water_map without the permanent layer, thinned to LAYER_PX like the case-study layers).
- "New flood water" reuses the case study's change PNG as it is, so its colours and km² are the Case
  studies ones.
- The radar backdrop is the case study's sar_<phase>.jpg.
- The locator is that change map shrunk to 360 px with a red box where the quick crop
  (app/samples/*_crop.tif) sits.

The km² are read from the case-study JSON (water_table / changes) and checked against the masks.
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
from app.render import thin, water_map  # noqa: E402
from src.predict import area_km2  # noqa: E402

SAMPLES = REPO / "app" / "samples"
OUT = ASSETS / "whole_area"
LOC_PX = 360

# sample file -> case-study event, phase of the flood scene, change id, region for "See flood potential", E1 mask
VIEWS = [
    {"sample": "demak_2024_09feb_s1_crop.tif", "event": "demak_2024", "phase": "during", "change": "change_wave1",
     "region": "demak_2024_16mar", "region_note": "wave1_is_training",
     "masks": [REPO / "outputs" / "demak_2024" / "demak_2024_during_e1_s1_mask.tif",
               REPO / "outputs" / "indonesia" / "demak_2024" / "demak_2024_during_e1_s1_mask.tif"]},
    {"sample": "cirebon_2025_01_s1_crop.tif", "event": "cirebon_2025", "phase": "jan", "change": "change_january",
     "region": "cirebon", "region_note": None,
     "masks": [REPO / "outputs" / "regions" / "cirebon" / "cirebon_water_e1.tif"]},
    {"sample": "kalsel_2021_21jan_s1_crop.tif", "event": "kalsel_2021", "phase": "during", "change": "change_flood",
     "region": "kalsel_2021", "region_note": None,
     "masks": [REPO / "outputs" / "kalsel_2021" / "kalsel_2021_during_e1_s1_mask.tif"]},
]


def side_km(bounds) -> tuple[float, float]:
    """Width and height in km of a lon/lat box (spherical, at the box's mid latitude)."""
    left, bottom, right, top = bounds
    lat = math.radians((bottom + top) / 2)
    return (right - left) * 111.32 * math.cos(lat), (top - bottom) * 110.57


def build(v: dict) -> dict:
    ev = json.loads((ASSETS / f"{v['event']}.json").read_text(encoding="utf-8"))
    bbox = ev["bbox"]
    mask_path = next((p for p in v["masks"] if p.exists()), None)
    if mask_path is None:
        raise FileNotFoundError(f"{v['event']}: no E1 mask ({', '.join(p.name for p in v['masks'])})")
    with rasterio.open(mask_path) as src:
        m, transform, crs, mb = src.read(1), src.transform, src.crs, src.bounds
    assert all(abs(a - b) < 1e-3 for a, b in zip(bbox, (mb.left, mb.bottom, mb.right, mb.top))), (v["event"], bbox, mb)

    ch = next(c for c in ev["changes"] if c["id"] == v["change"])
    row = next(r for r in ev["water_table"] if r["phase"] == v["phase"])
    all_mask = area_km2(m == 1, transform, crs)
    all_case = row.get("water_km2")
    if all_case is None:   # Cirebon's table has no total: the mask's own total (= Test a new area's water_km2)
        all_case = all_mask
    assert abs(all_case - all_mask) < 0.5, (v["event"], all_case, all_mask)
    new_km2 = ch["areas_km2"]["new flood water"]

    OUT.mkdir(parents=True, exist_ok=True)
    stem = v["event"]
    _write_png(OUT / f"{stem}_all_water.png", thin(water_map(m), LAYER_PX))

    # locator: case-study change map, shrunk, with the crop's box in red
    with rasterio.open(SAMPLES / v["sample"]) as src:
        cb = src.bounds
        crop_px = src.shape
    W, H = bbox[2] - bbox[0], bbox[3] - bbox[1]
    img = Image.open(ASSETS / ch["file"].removeprefix("assets/")).convert("RGB").resize((LOC_PX, LOC_PX), Image.BILINEAR)
    x0, x1 = (cb.left - bbox[0]) / W * LOC_PX, (cb.right - bbox[0]) / W * LOC_PX
    y0, y1 = (bbox[3] - cb.top) / H * LOC_PX, (bbox[3] - cb.bottom) / H * LOC_PX
    d = ImageDraw.Draw(img)
    d.rectangle([x0 - 1, y0 - 1, x1 + 1, y1 + 1], outline=(255, 255, 255), width=5)
    d.rectangle([x0, y0, x1, y1], outline=(214, 31, 31), width=3)
    img.save(OUT / f"{stem}_locator.png", optimize=True)

    box_w, box_h = side_km(bbox)
    crop_w, crop_h = side_km((cb.left, cb.bottom, cb.right, cb.top))
    sar = next((l["file"] for l in ev["layers"] if l["id"] == f"sar_{v['phase']}"), None)
    return {
        "sample": v["sample"], "event": v["event"], "phase": v["phase"], "date": row["date"],
        "before_date": next(r["date"] for r in ev["water_table"] if r["phase"] == ch["from"]),
        "bbox": bbox, "crop_bounds": [round(x, 5) for x in (cb.left, cb.bottom, cb.right, cb.top)],
        "crop_px": list(crop_px), "box_px": list(m.shape),
        "box_km": [round(box_w, 1), round(box_h, 1)], "crop_km": [round(crop_w, 1), round(crop_h, 1)],
        "crop_share_of_box": round(crop_w * crop_h / (box_w * box_h), 4),
        "images": {"radar": sar, "all": f"assets/whole_area/{stem}_all_water.png", "new": ch["file"],
                   "locator": f"assets/whole_area/{stem}_locator.png"},
        "all_water_km2": all_case, "new_flood_km2": new_km2,
        "already_water_km2": ch["areas_km2"]["permanent / already water"],
        "receded_km2": ch["areas_km2"]["water receded"],
        "region": v["region"], "region_note": v["region_note"],
        "mask_source": str(mask_path.relative_to(REPO)).replace("\\", "/"),
    }


def main() -> None:
    views = []
    for v in VIEWS:
        try:
            views.append(build(v))
            x = views[-1]
            print(f"{x['event']:13s} all water {x['all_water_km2']:7.1f} km2, new {x['new_flood_km2']:6.1f} km2, "
                  f"box {x['box_km'][0]}x{x['box_km'][1]} km, crop {x['crop_km'][0]}x{x['crop_km'][1]} km ({x['mask_source']})")
        except (FileNotFoundError, StopIteration) as e:
            print(f"skipped {v['event']}: {e}")
    (ASSETS / "whole_area.json").write_text(json.dumps(views, indent=1, ensure_ascii=False) + "\n", encoding="utf-8")


if __name__ == "__main__":
    main()
