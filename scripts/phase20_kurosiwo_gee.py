"""Phase 20: the Kuro Siwo events again, on the unfiltered Sentinel-1 images from Earth Engine. No training.

    python scripts/phase20_kurosiwo_gee.py fetch    # -> data/kurosiwo/gee/<act>.npz and gee/match.csv
    python scripts/phase20_kurosiwo_gee.py run      # -> outputs/radar_optimal/kurosiwo_gee*.csv

Phase 19 showed that the ranking depends on the speckle filter used by Kuro Siwo. The website uses Earth Engine
images, which are not filtered. Rules, committed before any score:
- same 27 events, windows, labels, models and thresholds as Phase 19; pixels of 10 m on the ground;
- the image is COPERNICUS/S1_GRD (dB, IW, VV + VH, nearest pixel). Of the passes within one day of the Kuro Siwo date
  the one that looks most like the Kuro Siwo radar is taken (correlation of smoothed VH; labels are not used);
- an event is left out if that correlation is under 0.7 or under 70 % of the labelled window has data;
- a shift between the two radar images (found from the radar, at most 5 pixels) is taken out before scoring;
- the website changes to the new U-Net only if the 95 % interval of its mean IoU minus E1 is above zero.
  Otherwise it keeps E1. The other models are scored for comparison and cannot win the place.
"""

from __future__ import annotations

import gzip
import math
import re
import sys
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import numpy as np
from scipy.ndimage import uniform_filter

REPO = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(REPO), str(REPO / "scripts")]
import phase19_kurosiwo as ks  # noqa: E402

G = ks.D / "gee"
SIDE = ks.N * ks.TILE                    # window side in Mercator metres
MIN_CORR, MIN_COVER, MAX_SHIFT = 0.7, 0.7, 5


def shape_of(ev: dict) -> int:
    return round(ks.N * ks.STEP * math.cos(math.radians(ev["lat"])))


def corners() -> dict[int, tuple[int, int]]:
    """Left and top of every window, from the outline of its first tile in the index."""
    grid = ks.SafeUnpickler(gzip.open(ks.D / "index.gz")).load()
    out = {}
    for ev in ks.events():
        c, r, _, key = ev["tiles"][0]
        x, y = map(int, re.match(r"POLYGON \(\((-?\d+) (-?\d+)", grid[key]["info"]["geom"]).groups())
        out[ev["act"]] = (x - c * ks.TILE, y + ks.TILE + r * ks.TILE)
    return out


def smooth(db: np.ndarray) -> np.ndarray:
    ok = np.isfinite(db)
    n = uniform_filter(ok.astype(np.float32), 5)
    s = uniform_filter(np.where(ok, np.clip(db, -35, 0), 0).astype(np.float32), 5)
    return np.where(ok & (n > 0.5), s / np.maximum(n, 1e-6), np.nan)


def corr(a: np.ndarray, b: np.ndarray) -> float:
    ok = np.isfinite(a) & np.isfinite(b)
    return float(np.corrcoef(a[ok], b[ok])[0, 1]) if ok.sum() > 1000 else -1.0


def move(a: np.ndarray, dy: int, dx: int) -> np.ndarray:
    """The picture moved down by dy and right by dx; the empty edge is NaN."""
    out = np.full_like(a, np.nan)
    h, w = a.shape[-2:]
    out[..., max(dy, 0):h + min(dy, 0), max(dx, 0):w + min(dx, 0)] = a[..., max(-dy, 0):h + min(-dy, 0), max(-dx, 0):w + min(-dx, 0)]
    return out


def best_shift(a: np.ndarray, ref: np.ndarray, m: int = MAX_SHIFT) -> tuple[int, int, float]:
    return max(((dy, dx, corr(move(a, dy, dx), ref)) for dy in range(-m, m + 1) for dx in range(-m, m + 1)), key=lambda q: q[2])


def one(ev: dict, corner: tuple[int, int]) -> dict:
    import ee

    from phase10_mmflood import to_db
    n, (left, top) = shape_of(ev), corner
    box = ee.Geometry.Rectangle([left, top - SIDE, left + SIDE, top], "EPSG:3857", False)
    day = ee.Date(ev["date"])
    col = (ee.ImageCollection("COPERNICUS/S1_GRD").filterBounds(box).filterDate(day.advance(-1, "day"), day.advance(2, "day"))
           .filter(ee.Filter.eq("instrumentMode", "IW")).filter(ee.Filter.listContains("transmitterReceiverPolarisation", "VV"))
           .filter(ee.Filter.listContains("transmitterReceiverPolarisation", "VH")))
    ids, orbits = col.aggregate_array("system:index").getInfo(), col.aggregate_array("relativeOrbitNumber_start").getInfo()
    ref = smooth(to_db(ks.resize(np.load(ks.D / f"{ev['act']}.npz")["s1"], (n, n), "average"))[1])
    passes, best = sorted({(re.search(r"_(\d{8})T", i).group(1), o) for i, o in zip(ids, orbits)}), None
    for d, o in passes:
        names = [i for i, q in zip(ids, orbits) if q == o and f"_{d}T" in i]
        img = ee.ImageCollection([ee.Image(f"COPERNICUS/S1_GRD/{i}") for i in names]).mosaic().select(["VV", "VH"]).toFloat().unmask(-999)
        a = ee.data.computePixels({"expression": img, "fileFormat": "NUMPY_NDARRAY", "grid": {
            "dimensions": {"width": n, "height": n}, "crsCode": "EPSG:3857",
            "affineTransform": {"scaleX": SIDE / n, "shearX": 0, "translateX": left, "shearY": 0, "scaleY": -SIDE / n, "translateY": top}}})
        db = np.stack([a["VV"], a["VH"]]).astype(np.float32)
        db[:, (db <= -900).any(axis=0)] = np.nan
        c = corr(smooth(db[1]), ref)
        if best is None or c > best[0]:
            best = (c, d, o, names, db)
    row = {"act": ev["act"], "country": ev["country"], "kuro_date": ev["date"], "passes": len(passes)}
    if best is None:
        return row | {"used": False, "why": "no image within a day"}
    c0, d, o, names, db = best
    dy, dx, c = best_shift(smooth(db[1]), ref)
    y = np.load(ks.D / f"{ev['act']}.npz")["y"]
    db = move(db, dy, dx)
    has = ks.resize(np.isfinite(db).all(axis=0).astype(np.float32), y.shape, "nearest")[0] == 1
    cover = float(has[y != 255].mean())
    ok = c >= MIN_CORR and cover >= MIN_COVER
    np.savez_compressed(G / f"{ev['act']}.npz", db=db)
    return row | {"gee_date": d, "orbit": o, "images": len(names), "corr_before": round(c0, 3), "corr": round(c, 3), "down": dy, "right": dx,
                  "cover": round(cover, 3), "used": ok, "why": "" if ok else "radar does not match" if c < MIN_CORR else "too little data"}


def fetch() -> None:
    import ee
    import pandas as pd
    ee.Initialize(project="banjir-binus")
    G.mkdir(parents=True, exist_ok=True)
    at = corners()
    with ThreadPoolExecutor(6) as ex:
        rows = list(ex.map(lambda e: one(e, at[e["act"]]), ks.events()))
    df = pd.DataFrame(rows)
    df.to_csv(G / "match.csv", index=False)
    print(df.to_string(index=False))


def images() -> dict[int, np.ndarray]:
    import pandas as pd
    m = pd.read_csv(G / "match.csv")
    return {int(a): np.load(G / f"{a}.npz")["db"] for a in m.loc[m["used"], "act"]}


if __name__ == "__main__":
    {"fetch": fetch, "run": lambda: ks.run(db_of=images(), name="kurosiwo_gee")}[sys.argv[1]]()
