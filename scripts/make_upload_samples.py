"""Cut the extra "use your own image" samples (2-band Sentinel-1, dB) from scenes already on disk; no download.

Each crop is a square window of SIZE px (as the Demak sample) placed where the existing E1 flood map has the most new
flood water, optionally only inside a lon/lat box. Written to app/samples/ (gitignored, like the Demak sample).

    python scripts/make_upload_samples.py
"""

from __future__ import annotations

import sys
from pathlib import Path

import numpy as np
import rasterio
from rasterio.windows import Window, from_bounds

REPO = Path(__file__).resolve().parents[1]
SIZE = 1100          # px per side (Demak sample: 1113); 2 x float32 with deflate stays under 10 MB
STEP = 50
MAX_MB = 10.0

SAMPLES = {
    "cirebon_2025_01_s1_crop.tif": {
        "scene": REPO / "data" / "regions" / "cirebon" / "cirebon_flood_s1.tif",
        "flood": REPO / "outputs" / "regions" / "cirebon" / "cirebon_new_flood_water.tif", "code": 1, "within": None},
    "kalsel_2021_21jan_s1_crop.tif": {
        "scene": REPO / "data" / "indonesia" / "kalsel_2021" / "kalsel_2021_during_s1.tif",
        "flood": REPO / "outputs" / "kalsel_2021" / "kalsel_2021_flood_change.tif", "code": 2,
        # the Martapura river corridor, from Martapura town to Banjarmasin
        "within": (114.55, -3.47, 114.92, -3.25)},
}


def best_window(flood: np.ndarray, size: int, rows: range, cols: range) -> tuple[int, int, int]:
    ii = np.pad(flood.astype(np.int64).cumsum(0).cumsum(1), ((1, 0), (1, 0)))
    best = (-1, 0, 0)
    for r in rows:
        for c in cols:
            n = ii[r + size, c + size] - ii[r, c + size] - ii[r + size, c] + ii[r, c]
            if n > best[0]:
                best = (int(n), r, c)
    return best


def make(name: str, spec: dict) -> dict | None:
    if not spec["scene"].exists() or not spec["flood"].exists():
        return {"name": name, "skipped": "source file missing"}
    with rasterio.open(spec["flood"]) as f:
        flood = f.read(1) == spec["code"]
        tf = f.transform
    h, w = flood.shape
    r0, r1, c0, c1 = 0, h - SIZE, 0, w - SIZE
    if spec["within"]:
        win = from_bounds(*spec["within"], transform=tf)
        r0, c0 = max(0, int(win.row_off)), max(0, int(win.col_off))
        r1 = min(h - SIZE, int(win.row_off + win.height) - SIZE)
        c1 = min(w - SIZE, int(win.col_off + win.width) - SIZE)
    n, r, c = best_window(flood, SIZE, range(r0, max(r0, r1) + 1, STEP), range(c0, max(c0, c1) + 1, STEP))
    out = REPO / "app" / "samples" / name
    with rasterio.open(spec["scene"]) as src:
        win = Window(c, r, SIZE, SIZE)
        data = src.read(window=win)
        prof = src.profile | {"width": SIZE, "height": SIZE, "transform": src.window_transform(win),
                              "compress": "deflate", "predictor": 3, "tiled": True, "blockxsize": 256, "blockysize": 256}
        with rasterio.open(out, "w", **prof) as dst:
            dst.write(data)
            dst.descriptions = src.descriptions
        bounds = rasterio.windows.bounds(win, src.transform)
    mb = out.stat().st_size / 1e6
    if mb > MAX_MB:
        out.unlink()
        return {"name": name, "skipped": f"{mb:.1f} MB > {MAX_MB} MB"}
    return {"name": name, "row": r, "col": c, "bounds": [round(b, 4) for b in bounds], "mb": round(mb, 2),
            "new_flood_px": n, "new_flood_frac": round(n / SIZE**2, 3)}


def main() -> None:
    for name, spec in SAMPLES.items():
        print(make(name, spec), flush=True)


if __name__ == "__main__":
    sys.exit(main())
