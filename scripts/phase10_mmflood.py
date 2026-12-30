"""Phase 10: score the water models on three MMFlood test scenes (Copernicus EMS flood masks). No training.

    python scripts/mmflood_fetch.py get ...        # the three scenes, their mask and hydro (data/mmflood/)
    python scripts/phase10_mmflood.py              # -> outputs/mmflood/results.csv, outputs/figures/mmflood/*.png
    python scripts/phase10_mmflood.py --set large  # -> outputs/mmflood/results_large.csv (second average)

Two sets of test scenes:
- "first": the largest scene of three countries (Guyana, Togo) plus the only Asian activation (Tajikistan);
- "large": the scene with the most EMS flood area in each country, among test scenes with at least 20 km² of
  EMS flood (data/mmflood/test_mask_areas.json, all 386 test masks). If fewer than three countries had such a
  scene, the largest available would be taken and its area noted; the 20 km² limit is never lowered. Three
  countries qualify (Togo, Guyana, Spain).
A scene without a hydro file is scored with no permanent water.

Per scene:
- MMFlood stores Sentinel-1 VV/VH as linear backscatter, so it is turned into dB (0 or less = NoData).
- The scene is written as a 2-band dB GeoTIFF and goes through the same E1 path as the case studies
  (src.region.water_mask): clip −30..5 dB, the run's normalisation stats, 512 px tiles with 64 px overlap,
  3-seed ensemble, threshold 0.5.
- The files are already ~10 m (0.00009°), not 20 m as the task assumed. So the main run is at the native
  grid, and the robustness run goes the other way: the scene is averaged 2×2 to ~20 m in linear power,
  predicted, and the prediction is brought back to the native grid (nearest) for scoring.
- hydro is on a slightly different grid with the same bounds, so it is reprojected onto the S1 grid (nearest).

Scoring (TP/FP/FN summed over the scene, NoData ignored):
- "flood": prediction minus permanent water (hydro) against the EMS mask, with hydro pixels left out;
- "all water": prediction against (EMS mask ∪ hydro).
- both again without the sea: neither label covers open sea (Guyana's scene is a quarter Atlantic), so sea
  that the model rightly calls water counts as a false alarm. Pixels with DEM ≤ 0 m that are in neither label
  are left out ("no sea" columns). This rule was set after looking at the Guyana figure, and is reported beside
  the plain scores, not instead of them.
Models: E1 (U-Net, radar), E7 (DeepLabV3+, radar), and Otsu on VH with the scene's own threshold.
"""

from __future__ import annotations

import json
import sys
import time
from pathlib import Path

import numpy as np
import rasterio
from rasterio.warp import Resampling, reproject

REPO = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO))

from src import region as rg  # noqa: E402
from src.baselines import otsu_from_vh  # noqa: E402
from src.predict import MASK_NODATA, area_km2, load_runs  # noqa: E402

D = REPO / "data" / "mmflood"
PROC = D / "proc"
OUT = REPO / "outputs" / "mmflood"
FIG = REPO / "outputs" / "figures" / "mmflood"
SETS = {
    "first": [("EMSR514", "EMSR514-0", "EMSR514-0-8"), ("EMSR470", "EMSR470-0", "EMSR470-0-8"), ("EMSR162", "EMSR162-2", "EMSR162-2-0")],
    "large": [("EMSR470", "EMSR470-0", "EMSR470-0-7"), ("EMSR514", "EMSR514-0", "EMSR514-0-7"), ("EMSR388", "EMSR388-0", "EMSR388-0-1")],
}
MIN_FLOOD_KM2 = 20.0
RUNS = {"E1": "e1_unet_s1", "E7": "e7_deeplab_s1"}


def read(path):
    with rasterio.open(path) as s:
        return s.read(), s.profile


def to_db(lin: np.ndarray) -> np.ndarray:
    out = np.full(lin.shape, np.nan, np.float32)
    ok = np.isfinite(lin) & (lin > 0)
    out[ok] = 10 * np.log10(lin[ok])
    return out


def onto(src_path, profile) -> np.ndarray:
    """A single-band raster resampled (nearest) onto the S1 grid; zeros if the file is missing."""
    if not Path(src_path).exists():
        return np.zeros((profile["height"], profile["width"]), np.uint8)
    with rasterio.open(src_path) as s:
        dst = np.zeros((profile["height"], profile["width"]), np.uint8)
        reproject(s.read(1), dst, src_transform=s.transform, src_crs=s.crs, dst_transform=profile["transform"],
                  dst_crs=profile["crs"], resampling=Resampling.nearest)
    return dst


def write_db(db: np.ndarray, profile, path: Path) -> None:
    p = dict(profile, count=2, dtype="float32", nodata=np.nan, compress="deflate")
    path.parent.mkdir(parents=True, exist_ok=True)
    with rasterio.open(path, "w", **p) as d:
        d.write(db.astype(np.float32))


def coarsen(lin: np.ndarray, profile):
    """2×2 mean in linear power (NoData if any of the four is missing) and the matching profile."""
    c, h, w = lin.shape
    h2, w2 = h // 2, w // 2
    x = lin[:, :h2 * 2, :w2 * 2].reshape(c, h2, 2, w2, 2)
    bad = ~(np.isfinite(x) & (x > 0)).all(axis=(2, 4))
    m = x.mean(axis=(2, 4))
    m[bad] = 0
    t = profile["transform"]
    p = dict(profile, height=h2, width=w2, transform=rasterio.Affine(t.a * 2, t.b, t.c, t.d, t.e * 2, t.f))
    return m, p


def score(pred: np.ndarray, truth: np.ndarray, valid: np.ndarray) -> dict:
    p, t = (pred == 1) & valid, (truth == 1) & valid
    tp, fp, fn = int((p & t).sum()), int((p & ~t).sum()), int((~p & t).sum())
    return {"iou": tp / (tp + fp + fn) if tp + fp + fn else None, "precision": tp / (tp + fp) if tp + fp else None,
            "recall": tp / (tp + fn) if tp + fn else None, "tp": tp, "fp": fp, "fn": fn}


def figure(name, vh_db, pred, ems, hydro, valid, path: Path, title: str = "E1 prediction (blue = water)",
           label: str = "EMS flood mask (blue); faded = permanent water") -> None:
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    k = max(1, int(np.ceil(max(vh_db.shape) / 900)))
    s = (slice(None, None, k), slice(None, None, k))
    grey = np.clip((np.nan_to_num(vh_db, nan=-30)[s] + 30) / 30, 0, 1)

    def colour(m):
        rgb = np.ones(m[s].shape + (3,)) * np.array([0xF2, 0xEF, 0xE6]) / 255
        rgb[hydro[s] == 1] = np.array([0x2F, 0x65, 0xA3]) / 255 * .35 + .65 * np.array([0xF2, 0xEF, 0xE6]) / 255
        rgb[m[s] == 1] = np.array([0x2F, 0x65, 0xA3]) / 255
        rgb[~valid[s]] = .62
        return rgb

    fig, ax = plt.subplots(1, 3, figsize=(15, 5.4))
    ax[0].imshow(grey, cmap="gray"); ax[0].set_title(f"{name}: radar (VH, dB)")
    ax[1].imshow(colour(pred)); ax[1].set_title(title)
    ax[2].imshow(colour(ems)); ax[2].set_title(label)
    for a in ax:
        a.set_axis_off()
    fig.tight_layout()
    path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(path, dpi=110)
    plt.close(fig)


def main() -> None:
    import argparse
    import torch  # noqa: F401
    ap = argparse.ArgumentParser()
    ap.add_argument("--set", default="first", choices=list(SETS))
    args = ap.parse_args()
    SCENES = SETS[args.set]
    act = json.loads((D / "activations.json").read_text(encoding="utf-8"))
    models = {k: load_runs([REPO / "outputs" / f"{v}_s{s}" for s in (42, 0, 1)], None) for k, v in RUNS.items()}
    rows, manifest = [], []
    for code, folder, stem in SCENES:
        t0 = time.time()
        base = D / "mmflood" / folder
        lin, prof = read(base / "s1_raw" / f"{stem}.tif")
        prof = dict(prof, count=2)
        ems = read(base / "mask" / f"{stem}.tif")[0][0] >= 0.5
        hydro = onto(base / "hydro" / f"{stem}.tif", prof)
        db = to_db(lin)
        valid = np.isfinite(db).all(axis=0)
        db_path = PROC / f"{stem}_s1_db_10m.tif"
        write_db(db, prof, db_path)
        lin20, p20 = coarsen(lin, prof)
        db20_path = PROC / f"{stem}_s1_db_20m.tif"
        write_db(to_db(lin20), p20, db20_path)
        h, w = db.shape[1:]
        T, C = prof["transform"], prof["crs"]
        info = act[code]
        manifest.append({"set": args.set, "has_hydro": (base / "hydro" / f"{stem}.tif").exists(), "emsr": code, "scene": stem, "country": info["country"], "title": info["title"],
                         "event_start": info["start"], "event_end": info["end"], "subset": info["subset"],
                         "files": [f"mmflood/{folder}/{k}/{stem}.tif" for k in ("s1_raw", "mask", "hydro", "DEM")],
                         "px": [w, h], "pixel_deg": [round(T.a, 7), round(-T.e, 7)],
                         "km": [round(w * T.a * 111.32 * np.cos(np.radians(info["lat"])), 1), round(h * -T.e * 110.57, 1)]})
        flood_truth = (ems & (hydro != 1)).astype(np.uint8)
        all_truth = (ems | (hydro == 1)).astype(np.uint8)
        dem = read(base / "DEM" / f"{stem}.tif")[0][0]
        sea = (dem <= 0) & ~ems & (hydro != 1) if dem.shape == ems.shape else np.zeros_like(ems)
        land = valid & (hydro != 1)
        preds = {}
        for res, path in (("10m", db_path), ("20m", db20_path)):
            for k, loaded in models.items():
                m = rg.water_mask(loaded, path)
                if res == "20m":
                    m = np.kron(m, np.ones((2, 2), np.uint8))
                    m = np.pad(m, ((0, h - m.shape[0]), (0, w - m.shape[1])), mode="edge")
                preds[(k, res)] = m
            vh = to_db(lin20)[1] if res == "20m" else db[1]
            o = otsu_from_vh(vh)
            if res == "20m":
                o = np.kron(o, np.ones((2, 2), np.uint8))
                o = np.pad(o, ((0, h - o.shape[0]), (0, w - o.shape[1])), mode="edge")
            preds[("Otsu", res)] = o
        for (k, res), m in preds.items():
            wet = (m == 1) & valid
            a = score(wet.astype(np.uint8), flood_truth, land)
            b = score(wet.astype(np.uint8), all_truth, valid)
            a2 = score(wet.astype(np.uint8), flood_truth, land & ~sea)
            b2 = score(wet.astype(np.uint8), all_truth, valid & ~sea)
            rows.append({"emsr": code, "country": info["country"], "model": k, "res": res,
                         "flood_iou": a["iou"], "flood_precision": a["precision"], "flood_recall": a["recall"],
                         "all_iou": b["iou"], "all_precision": b["precision"], "all_recall": b["recall"],
                         "flood_iou_nosea": a2["iou"], "flood_precision_nosea": a2["precision"], "flood_recall_nosea": a2["recall"],
                         "all_iou_nosea": b2["iou"], "sea_frac": float(sea.mean()),
                         "pred_flood_km2": area_km2(wet & (hydro != 1), T, C), "ems_flood_km2": area_km2(flood_truth.astype(bool) & valid, T, C),
                         "pred_water_km2": area_km2(wet, T, C), "ems_all_km2": area_km2(all_truth.astype(bool) & valid, T, C),
                         "nodata_frac": float(1 - valid.mean())})
        figure(f"{code} ({info['country']})", db[1], preds[("E1", "10m")], ems.astype(np.uint8), hydro, valid,
               FIG / f"{stem}_radar_e1_ems.png")
        print(f"{code} {info['country']}: {w}×{h} px, {time.time() - t0:.0f} s")
    import pandas as pd
    OUT.mkdir(parents=True, exist_ok=True)
    df = pd.DataFrame(rows)
    df.to_csv(OUT / ("results.csv" if args.set == "first" else f"results_{args.set}.csv"), index=False)
    old = json.loads((D / "manifest.json").read_text(encoding="utf-8"))["scenes"] if (D / "manifest.json").exists() else []
    manifest = [m for m in old if m.get("set", "first") != args.set and m["scene"] not in {x["scene"] for x in manifest}] + manifest
    (D / "manifest.json").write_text(json.dumps({
        "source": "MMFlood (Montello et al., IEEE Access 2022), Zenodo record 6534637, mmflood.zip",
        "url": "https://zenodo.org/records/6534637", "license": "CC BY 4.0 (per the Zenodo record)",
        "how": "single members read with HTTP range requests (scripts/mmflood_fetch.py); the zip was not downloaded",
        "scenes": manifest}, indent=1), encoding="utf-8")
    pd.set_option("display.width", 200)
    print(df[["emsr", "country", "model", "res", "flood_iou", "all_iou", "flood_iou_nosea", "all_iou_nosea",
              "flood_precision", "flood_recall", "pred_flood_km2", "ems_flood_km2", "sea_frac"]].round(3).to_string(index=False))


if __name__ == "__main__":
    main()
