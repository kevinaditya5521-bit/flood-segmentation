"""Phase 11 helpers: UTM chip grid, the S2-only label rule and the scoring of eval_indo_labels."""

import sys
from pathlib import Path

import numpy as np
import rasterio

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts"))
import eval_indo_labels as ev  # noqa: E402
import indo_labels as L  # noqa: E402


def test_grid_cells_are_5120_m_and_inside_the_box():
    from rasterio.warp import transform
    for a in L.AREAS.values():
        cells = L.grid_cells(a)
        assert len(cells) >= 60
        for _, _, x0, y1 in cells:
            assert x0 % L.CELL == 0 and y1 % L.CELL == 0
        xs, ys = transform(f"EPSG:{a['epsg']}", "EPSG:4326", [c[2] for c in cells] + [c[2] + L.CELL for c in cells],
                           [c[3] for c in cells] + [c[3] - L.CELL for c in cells])
        lo, la, hi, ha = a["bbox"]
        assert min(xs) >= lo - 1e-6 and max(xs) <= hi + 1e-6 and min(ys) >= la - 1e-6 and max(ys) <= ha + 1e-6


def test_label_rule_water_dry_and_nodata(tmp_path):
    # one pixel each: open water, vegetation, cloud (SCL 9), shadow (SCL 3)
    bands = {"B2": [500, 400, 3000, 300], "B3": [800, 600, 3000, 300], "B4": [600, 400, 3000, 300],
             "B8": [300, 3000, 3000, 300], "B11": [200, 1800, 3000, 300], "B12": [100, 1200, 3000, 300],
             "SCL": [6, 4, 9, 3]}
    x = np.array([bands[b] for b in L.S2_BANDS], np.int16).reshape(len(L.S2_BANDS), 1, 4)
    p = tmp_path / "s2.tif"
    with rasterio.open(p, "w", driver="GTiff", width=4, height=1, count=x.shape[0], dtype="int16",
                       crs="EPSG:32749", transform=rasterio.Affine(10, 0, 0, 0, -10, 0)) as d:
        d.write(x)
    assert L.make_label(p)[0].tolist() == [1, 0, -1, -1]


def test_scores_ignore_nodata():
    pred = np.array([1, 1, 0, 1], np.uint8)
    label = np.array([1, 0, 1, -1], np.int16)
    r = ev.score(pred, label, label >= 0)
    assert (r["tp"], r["fp"], r["fn"]) == (1, 1, 1)
    assert np.isclose(ev.metrics(1, 1, 1)["iou"], 1 / 3)
