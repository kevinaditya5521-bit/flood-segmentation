"""Case-study tab for a prepared region with several floods (Cirebon 2025), from data/regions/ files.

    python -m app.build_region_case            # -> app/static/assets/cirebon_2025.json + assets/cirebon_2025/

Unlike app.build_assets (Demak and Kalimantan, built from the Phase 7 case-study outputs), this
builds one event from prepared regions: E1 water for every radar scene, and one change map per
flood. New flood water follows src.region exactly (minus JRC permanent water, minus the water of
the flood's own pre-flood scene, minus water with HAND > HAND_MAX_M), so the km² equal the
"Test a new area" numbers. Only this event's files are written; events.json gets one entry.
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np
import rasterio

from app.build_assets import ASSETS, LAYER_PX, _write_jpg, _write_png
from app.render import change_map, sar_grey, thin, water_map
from src import region as rg
from src.predict import CHANGE_CLASSES, MASK_NODATA, area_km2

REPO = Path(__file__).resolve().parents[1]
D = REPO / "data" / "regions"

CIREBON_CASE = {
    "event": "cirebon_2025", "short": "Cirebon 2025",
    "title": "Cirebon, West Java: two floods in 2025 (January and December)",
    "summary": "Two floods in the same box, eleven months apart. In January 2025 (17-18 Jan) rivers overflowed in "
               "Kota and Kabupaten Cirebon, which BPBD Kota called the worst flood in five years. In December 2025 "
               "(13-15 Dec) 22 villages in 10 districts flooded, including Arjawinangun, Panguragan and Gunung Jati. "
               "Each flood is compared with its own dry scene before it, with the radar model.",
    "description": "Box [108.35, -6.80, 108.80, -6.35]: Kota Cirebon and the north of the regency. January: "
                   "Sentinel-1A ascending track 25 (18:07 local time); December: descending track 149 (05:25).",
    "bbox": [108.35, -6.80, 108.80, -6.35],
    "timezone": {"name": "WIB", "utc_offset": 7},
    "baseline": "before_jan",
    # phase -> (S1 scene, local date, label); in time order
    "phases": {
        "before_jan": (D / "cirebon" / "cirebon_before_s1.tif", "2024-12-25", "before January flood"),
        "jan": (D / "cirebon" / "cirebon_flood_s1.tif", "2025-01-18", "January flood"),
        "before_dec": (D / "cirebon_2025_12" / "cirebon_2025_12_before_s1.tif", "2025-11-11", "before December flood"),
        "dec": (D / "cirebon_2025_12" / "cirebon_2025_12_flood_s1.tif", "2025-12-17", "December flood"),
        "dec29": (D / "cirebon_2025_12" / "cirebon_2025_12_flood29_s1.tif", "2025-12-29",
                  "likely mixed with planting water"),
    },
    "changes": {"january": ("before_jan", "jan"), "december": ("before_dec", "dec")},
    "change_notes": {
        "january": "New water against 25 Dec 2024, ascending track 25. Mostly on rice fields west of the city; little "
                   "is seen in Kota Cirebon itself, where radar misses water between buildings.",
        "december": "New water against 11 Nov 2025, descending track 149, four days after the flood began. A weak "
                    "signal: part of the water may already have drained.",
    },
    "permanent": D / "cirebon" / "cirebon_jrc.tif",
    "terrain": D / "cirebon" / "cirebon_terrain30m.tif",
    "map_presets": [
        ["January: before vs during", "water_before_jan", "water_jan"],
        ["December: before vs during", "water_before_dec", "water_dec"],
        ["January flood vs December flood", "water_jan", "water_dec"],
    ],
    "notes_box": [
        "The labels can include rice-paddy water: about 94% of the new water falls on cropland (ESA WorldCover).",
        "Radar sees little water among buildings, so flooding in Kota Cirebon is undercounted.",
        "Different orbits: January is ascending track 25 (evening), December descending track 149 (morning).",
        "29 Dec 2025 is shown for comparison only: it is probably mixed with late-December planting water.",
    ],
}


def change_from_masks(before: np.ndarray, water: np.ndarray, permanent: np.ndarray, hand10: np.ndarray,
                      hand_max: float = rg.HAND_MAX_M) -> np.ndarray:
    """Change classes (src.predict.CHANGE_CLASSES) with the src.region rule for new flood water.

    1 = water now that is permanent or was already water before; 2 = new flood water (not permanent, dry
    before, HAND <= hand_max); 3 = water before that is gone; 0 = dry, or new water dropped by the HAND
    filter; 255 = no data on either date.
    """
    nodata = (water == MASK_NODATA) | (before == MASK_NODATA)
    wet, was, perm = water == 1, before == 1, permanent == 1
    out = np.zeros(water.shape, np.uint8)
    out[wet & (perm | was)] = 1
    out[wet & ~perm & ~was & ~(hand10 > hand_max)] = 2
    out[was & ~wet & ~perm] = 3
    out[nodata] = MASK_NODATA
    return out


def build_region_case(spec: dict, loaded_e1, assets: Path = ASSETS, log=print, masks_dir: Path | None = None) -> dict:
    """Write assets/<event>.json and its layers; add the event to assets/events.json if it is missing.

    masks_dir: folder with <event>_<phase>_unet_mask.tif files to use instead of running the model."""
    name = spec["event"]
    lay, rel = Path(assets) / name, f"assets/{name}"
    lay.mkdir(parents=True, exist_ok=True)
    with rasterio.open(spec["permanent"]) as src:
        permanent = (src.read(1) >= 1).astype(np.uint8)
    terrain, t_names, _ = rg.validate_terrain(spec["terrain"])
    hand10 = rg.upsample(np.nan_to_num(terrain[t_names.index("hand")], nan=0.0, neginf=0.0, posinf=0.0))

    masks, layers, rows, transform, crs = {}, [], [], None, None
    for ph, (s1, date, label) in spec["phases"].items():
        prof = rg.validate_s1(s1)
        transform, crs = prof["transform"], prof["crs"]
        if masks_dir is not None:
            with rasterio.open(Path(masks_dir) / f"{name}_{ph}_unet_mask.tif") as src:
                m = src.read(1)
        else:
            m = rg.water_mask(loaded_e1, s1)
        if m.shape != permanent.shape or hand10.shape != m.shape:
            raise ValueError(f"{Path(s1).name}: grid {m.shape} differs from the permanent-water / HAND grid")
        masks[ph] = m
        _write_png(lay / f"water_{ph}.png", thin(water_map(m, permanent), LAYER_PX))
        layers.append({"id": f"water_{ph}", "phase": ph, "kind": "water", "file": f"{rel}/water_{ph}.png"})
        raw, _ = rg._read_s1(s1)
        _write_jpg(lay / f"sar_{ph}.jpg", sar_grey(thin(raw[1], LAYER_PX)))
        layers.append({"id": f"sar_{ph}", "phase": ph, "kind": "sar", "file": f"{rel}/sar_{ph}.jpg"})
        rows.append({"phase": ph, "date": date, "label": label, "local_time": date,
                     "water_outside_permanent_km2": area_km2((m == 1) & (permanent != 1), transform, crs),
                     "new_vs_before_km2": None, "nodata_frac": float((m == MASK_NODATA).mean())})
        log(f"{ph:11s} {date}  water outside permanent {rows[-1]['water_outside_permanent_km2']:7.1f} km2")

    flood_before = {to: frm for frm, to in spec["changes"].values()}
    flood_before.setdefault("dec29", "before_dec")
    for r in rows:   # new water of every flood scene against its own pre-flood scene (src.region rule)
        if r["phase"] in flood_before:
            c = change_from_masks(masks[flood_before[r["phase"]]], masks[r["phase"]], permanent, hand10)
            r["new_vs_before_km2"] = area_km2(c == 2, transform, crs)

    changes = []
    for cname, (a, b) in spec["changes"].items():
        c = change_from_masks(masks[a], masks[b], permanent, hand10)
        _write_png(lay / f"change_{cname}.png", thin(change_map(c), LAYER_PX))
        changes.append({"id": f"change_{cname}", "wave": cname, "from": a, "to": b, "file": f"{rel}/change_{cname}.png",
                        "note": spec["change_notes"].get(cname),
                        "areas_km2": {CHANGE_CLASSES[k]: area_km2(c == k, transform, crs) for k in (1, 2, 3)},
                        "nodata_km2": area_km2(c == MASK_NODATA, transform, crs)})
        log(f"change {cname}: new flood water {changes[-1]['areas_km2']['new flood water']:.1f} km2")

    out = {
        "event": name, "title": spec["title"], "short": spec["short"], "summary": spec["summary"],
        "description": spec["description"], "verified": True, "hard_case": False, "bbox": spec["bbox"],
        "timezone": spec["timezone"], "baseline": spec["baseline"], "markers": [],
        "phases": list(spec["phases"]), "phase_labels": {p: v[2] for p, v in spec["phases"].items()},
        "notes": {}, "water_table": rows, "rainfall": [], "agreement": [], "optical": [], "layers": layers,
        "changes": changes, "missing_inputs": [], "map_presets": spec["map_presets"],
        "notes_box": spec["notes_box"], "show_year": True, "hide_timeline": True, "hide_optical": True,
        "rule": "New flood water as in Test a new area: radar water minus JRC permanent water, minus the water of the "
                "flood's own pre-flood scene, minus water with HAND > 15 m.",
    }
    (Path(assets) / f"{name}.json").write_text(json.dumps(out, indent=1, default=float), encoding="utf-8")
    idx_path = Path(assets) / "events.json"
    events = json.loads(idx_path.read_text(encoding="utf-8")) if idx_path.exists() else []
    if not any(e["event"] == name for e in events):
        events.append({"event": name, "short": spec["short"], "title": spec["title"]})
        idx_path.write_text(json.dumps(events, indent=1), encoding="utf-8")
    return out


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--device", default=None)
    args = ap.parse_args()
    import torch

    from src.radar_model import load_radar

    device = torch.device(args.device) if args.device else None
    out = build_region_case(CIREBON_CASE, load_radar(device=device))
    print("wrote", ASSETS / f"{out['event']}.json", f"({len(out['layers'])} layers, {len(out['changes'])} change maps)")


if __name__ == "__main__":
    main()
