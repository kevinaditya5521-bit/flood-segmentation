"""Old (E1) against new (U-Net, Phase 16) water maps for Demak, Cirebon and South Kalimantan: km2 and pictures.

    python scripts/compare_old_new_maps.py     # -> outputs/web_unet/compare.csv, outputs/figures/web_unet/*.png
"""

from __future__ import annotations

import sys
from pathlib import Path

import matplotlib
import numpy as np
import pandas as pd
import rasterio

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402

REPO = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(REPO), str(REPO / "scripts")]
from app.render import new_flood_map, sar_grey, thin  # noqa: E402
from make_whole_area_views import cirebon_change  # noqa: E402
from src.predict import _read_s1, area_km2, change_classes  # noqa: E402

NEW = REPO / "outputs" / "web_unet"
FIG = REPO / "outputs" / "figures" / "web_unet"
O = REPO / "outputs"
OLD = {"demak_2024": [O / "indonesia/demak_2024" / f"demak_2024_{p}_e1_s1_mask.tif" for p in ("before", "during")],
       "cirebon_2025": [O / "regions/cirebon" / f"cirebon_{p}water_e1.tif" for p in ("before_", "")],
       "kalsel_2021": [O / "kalsel_2021" / f"kalsel_2021_{p}_e1_s1_mask.tif" for p in ("before", "during")]}
SCENES = {"demak_2024": ("before", "during", "data/indonesia/demak_2024/demak_2024_during_s1.tif", "data/indonesia/demak_2024/demak_2024_jrc.tif"),
          "cirebon_2025": ("before_jan", "jan", "data/regions/cirebon/cirebon_flood_s1.tif", None),
          "kalsel_2021": ("before", "during", "data/indonesia/kalsel_2021/kalsel_2021_during_s1.tif", "data/indonesia/kalsel_2021/kalsel_2021_jrc.tif")}


def read(p):
    with rasterio.open(p) as s:
        return s.read(1), s.transform, s.crs


def main() -> None:
    FIG.mkdir(parents=True, exist_ok=True)
    rows = []
    for ev in SCENES:
        a, b, s1, jrc = SCENES[ev]
        old = [read(p)[0] for p in OLD[ev]]
        (n0, T, C), (n1, _, _) = (read(NEW / ev / f"{ev}_{p}_unet_mask.tif") for p in (a, b))
        ch = (lambda x, y: cirebon_change(x, y)) if jrc is None else (lambda x, y, j=read(REPO / jrc)[0]: change_classes(x, y, j))
        maps = {"E1 (lama)": (*old, ch(*old)), "U-Net baru": (n0, n1, ch(n0, n1))}
        for k, (p, q, c) in maps.items():
            rows.append({"event": ev, "model": k, "before_km2": area_km2(p == 1, T, C), "during_km2": area_km2(q == 1, T, C),
                         "new_flood_km2": area_km2(c == 2, T, C), "receded_km2": area_km2(c == 3, T, C)})
        w = [m[1] == 1 for m in maps.values()]
        f = [m[2] == 2 for m in maps.values()]
        rows[-1] |= {"agree_during_iou": (w[0] & w[1]).sum() / (w[0] | w[1]).sum(), "agree_flood_iou": (f[0] & f[1]).sum() / (f[0] | f[1]).sum()}
        vh = _read_s1(REPO / s1)[0][1]
        fig, ax = plt.subplots(1, 3, figsize=(19, 7))
        ax[0].imshow(sar_grey(thin(vh, 1250)), cmap="gray")
        ax[0].set_title(f"{ev}: radar saat banjir")
        for x, (k, m), r in zip(ax[1:], maps.items(), rows[-2:]):
            x.imshow(thin(new_flood_map(m[2]), 1250))
            x.set_title(f"{k}: air banjir baru {r['new_flood_km2']:.0f} km²")
        for x in ax:
            x.axis("off")
        fig.tight_layout()
        fig.savefig(FIG / f"{ev}_lama_vs_baru.png", dpi=90)
        plt.close(fig)
    df = pd.DataFrame(rows)
    df.to_csv(NEW / "compare.csv", index=False)
    print(df.round(3).to_string(index=False))


if __name__ == "__main__":
    main()
