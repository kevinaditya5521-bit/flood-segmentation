"""Phase 9 (B2, Java areas): flood maps of the prepared regions with each radar model (E1, E6, E7).

    python scripts/phase9_regions.py --regions cirebon karawang ... [--models e1_unet_s1 e6_segformer_s1 e7_deeplab_s1]

For each region and model this runs the region pipeline (src.region.run_region: the same new-water, permanent
water, HAND and sea rules as the website) with that model's 3-seed ensemble, into
outputs/phase9_regions/<model>/<region>/. The website's cache (outputs/regions/) and the labels the
susceptibility models were scored on are not touched. Then it writes outputs/phase9_regions/summary.csv:
km² of new flood water per model and the IoU of each model's flood map against E1's ("no optical check": no
Sentinel-2 scene of these dates is on the laptop).
"""

from __future__ import annotations

import argparse
import json
import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd
import rasterio

REPO = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO))

from src import region as rg  # noqa: E402
from src.predict import MASK_NODATA, load_runs  # noqa: E402
from src.susceptibility import load_saved_model  # noqa: E402

OUT = REPO / "outputs" / "phase9_regions"
MODELS = ("e1_unet_s1", "e6_segformer_s1", "e7_deeplab_s1")
REGIONS = ("cirebon", "karawang", "pekalongan", "subang_2021_02", "pati_2023_03", "grobogan_2025_03", "serang_2026_01")


def mask_iou(a: np.ndarray, b: np.ndarray) -> float:
    """IoU of two 0/1 masks over the pixels valid in both (MASK_NODATA = not scored)."""
    ok = (a != MASK_NODATA) & (b != MASK_NODATA)
    x, y = (a == 1) & ok, (b == 1) & ok
    union = (x | y).sum()
    return float((x & y).sum() / union) if union else float("nan")


def read_mask(path: Path) -> np.ndarray:
    with rasterio.open(path) as src:
        return src.read(1)


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--regions", nargs="+", default=list(REGIONS))
    ap.add_argument("--models", nargs="+", default=list(MODELS), choices=MODELS)
    args = ap.parse_args()
    bundle = None
    rows = []
    for exp in args.models:
        loaded = load_runs([REPO / "outputs" / f"{exp}_s{s}" for s in (42, 0, 1)])
        bundle = bundle or load_saved_model(device=loaded[2])
        for name in args.regions:
            out = OUT / exp / name
            done = out / "summary.json"
            if done.exists():
                s = json.loads(done.read_text(encoding="utf-8"))
                secs = None
            else:
                t0 = time.time()
                s = rg.run_region(name, loaded, bundle, out, log=lambda *_: None)
                s.pop("arrays", None)
                secs = time.time() - t0
            a = s["areas_km2"]
            rows.append({"region": name, "model": exp, "new_water_km2": a["new_water_km2"],
                         "new_water_hand_km2": a["new_water_hand_km2"], "water_km2": a["water_km2"],
                         "flood_file": str(out / s["files"]["flood"]), "seconds": secs})
            print(f"{exp:16s} {name:18s} new water {a['new_water_hand_km2']:7.1f} km² (HAND), "
                  f"{a['new_water_km2']:7.1f} before HAND" + (f"  {secs:.0f} s" if secs else "  (reused)"), flush=True)
    df = pd.DataFrame(rows)
    ious = []
    for name, g in df.groupby("region"):
        files = dict(zip(g.model, g.flood_file))
        if "e1_unet_s1" not in files:
            continue
        ref = read_mask(Path(files["e1_unet_s1"]))
        for exp, f in files.items():
            if exp != "e1_unet_s1":
                ious.append({"region": name, "model": exp, "iou_vs_e1": mask_iou(read_mask(Path(f)), ref)})
    if ious:
        df = df.merge(pd.DataFrame(ious), on=["region", "model"], how="left")
    df["optical_check"] = "none (no local S2 within ±7 days)"
    OUT.mkdir(parents=True, exist_ok=True)
    df.drop(columns=["flood_file"]).to_csv(OUT / "summary.csv", index=False)
    print(df.drop(columns=["flood_file"]).round(3).to_string(index=False))


if __name__ == "__main__":
    main()
