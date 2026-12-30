"""Phase 20: moving and matching two radar images. No downloads or checkpoints."""

import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts"))
import phase20_kurosiwo_gee as P  # noqa: E402


def test_shift_is_found_and_taken_out():
    ref = P.smooth(np.random.default_rng(0).normal(-15, 4, (120, 120)).astype(np.float32))
    a = P.move(ref, 3, -2)
    dy, dx, c = P.best_shift(a, ref)
    assert (dy, dx) == (-3, 2) and c > 0.999
    b = P.move(a, dy, dx)
    ok = np.isfinite(b) & np.isfinite(ref)
    assert ok.mean() > 0.9 and np.allclose(b[ok], ref[ok])


def test_move_keeps_both_bands_together():
    a = np.arange(32, dtype=np.float32).reshape(2, 4, 4)
    b = P.move(a, 1, 0)
    assert np.isnan(b[:, 0]).all() and (b[:, 1:] == a[:, :-1]).all() and (P.move(a, 0, 0) == a).all()


def test_windows_have_the_same_ground_size():
    for ev in P.ks.events():
        assert abs(P.shape_of(ev) / np.cos(np.radians(ev["lat"])) - 1344) < 2
