"""Phase 10 helpers: linear -> dB, 2×2 coarsening and scene scoring (no data needed)."""

import sys
from pathlib import Path

import numpy as np
import rasterio

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts"))
import phase10_mmflood as p10  # noqa: E402


def test_to_db_marks_zero_as_nodata():
    db = p10.to_db(np.array([[1.0, 0.1, 0.0, -1.0]], np.float32))
    assert np.allclose(db[0, :2], [0.0, -10.0]) and np.isnan(db[0, 2:]).all()


def test_coarsen_averages_in_linear_power_and_drops_incomplete_blocks():
    lin = np.ones((2, 4, 4), np.float32)
    lin[:, 0, 0] = 3.0
    lin[:, 3, 3] = 0.0
    prof = {"transform": rasterio.Affine(1, 0, 0, 0, -1, 4), "height": 4, "width": 4}
    m, p = p10.coarsen(lin, prof)
    assert m.shape == (2, 2, 2) and p["width"] == 2 and p["transform"].a == 2
    assert np.isclose(m[0, 0, 0], 1.5) and m[0, 1, 1] == 0


def test_score_ignores_invalid_pixels():
    pred = np.array([1, 1, 0, 0, 1], np.uint8)
    truth = np.array([1, 0, 1, 0, 1], np.uint8)
    valid = np.array([1, 1, 1, 1, 0], bool)
    s = p10.score(pred, truth, valid)
    assert (s["tp"], s["fp"], s["fn"]) == (1, 1, 1) and np.isclose(s["iou"], 1 / 3)
