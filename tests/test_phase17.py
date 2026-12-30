"""Phase 17 comparison: tiling of the tuned radar model and the bootstrap helpers. No checkpoints needed."""

import sys
from pathlib import Path

import numpy as np
import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts"))
import phase17_radar_model as P  # noqa: E402


class Dark(torch.nn.Module):
    """Says water where VH (normalised) is low."""

    def forward(self, x):
        return -20 * (x[:, 1:2] + 1)


def test_scene_tiles_line_up():
    db = np.full((2, 700, 300), -10.0, np.float32)      # larger than a tile in one direction, smaller in the other
    db[:, 480:560, 100:200] = -35.0                      # water across a tile border
    db[:, :20] = np.nan
    m = P.new_mask([Dark().to(P.R.DEV)], 0.5, db)
    want = np.zeros((700, 300), np.uint8)
    want[480:560, 100:200] = 1
    assert m.shape == want.shape and (m == want).all()


def test_paired_bootstrap():
    good, bad = np.tile([90, 5, 5], (30, 1)), np.tile([50, 25, 25], (30, 1))
    lo, hi = P.boot_diff(good, bad)
    assert 0.35 < lo <= hi < 0.45
    assert P.boot_diff(good, good) == [0.0, 0.0]
