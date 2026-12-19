"""Tests for the 'Perbaikan CNN' experiment (src.cnn_fix): no real data needed."""

import numpy as np
import pytest
import torch

pytest.importorskip("segmentation_models_pytorch")

from src import cnn_fix as cf  # noqa: E402
from src.susceptibility import LogReg  # noqa: E402

DEV = torch.device("cpu")


def _logreg(n=4, seed=0):
    torch.manual_seed(seed)
    m = LogReg(n)
    with torch.no_grad():
        m.lin.weight.normal_()
        m.lin.bias.fill_(-0.3)
    return m.eval()


def test_residual_with_zero_output_layer_is_exactly_the_logistic_regression():
    lr = _logreg()
    net = cf.ResidualNet(lr, 4).eval()
    x = torch.randn(2, 4, 64, 64)
    with torch.no_grad():
        assert torch.equal(net(x), lr(x))
        assert torch.count_nonzero(net.correction(x)) == 0


def test_residual_freezes_the_logistic_regression_and_copies_it():
    lr = _logreg()
    net = cf.ResidualNet(cf.logreg_from(lr), 4)
    assert not any(p.requires_grad for p in net.lin.parameters())
    assert all(p.requires_grad for p in net.cnn.parameters())
    with torch.no_grad():
        net.lin.lin.weight.add_(1.0)
    assert not torch.equal(net.lin.lin.weight, lr.lin.weight)   # logreg_from copied, the original is untouched


def test_overlap_prediction_has_the_input_size_and_matches_a_constant_model():
    class Const(torch.nn.Module):
        def forward(self, x):
            return torch.zeros(x.shape[0], 1, *x.shape[2:])
    x = np.random.default_rng(0).normal(size=(4, 150, 97)).astype(np.float32)
    p = cf.predict_weighted([Const()], x, DEV, tile=64, overlap=32)
    assert p.shape == (150, 97)
    assert np.allclose(p, 0.5)


def test_overlap_prediction_equals_plain_for_a_per_pixel_model():
    lr = _logreg()
    x = np.random.default_rng(1).normal(size=(4, 130, 140)).astype(np.float32)
    a = cf.predict_weighted([lr], x, DEV, tile=64, overlap=32)
    b = cf.predict_weighted([lr], x, DEV, tile=64, overlap=0)
    assert np.allclose(a, b, atol=1e-6)    # a 1x1 model doesn't care about the tiling


def test_centre_weights_peak_in_the_middle():
    w = cf.centre_weights(64)
    assert w.shape == (64, 64)
    assert w[32, 32] > w[0, 0] > 0
    assert np.allclose(w, w.T)


def test_tile_edge_distance():
    d = cf.tile_edge_distance((100, 100), tile=64, overlap=32)
    assert d.shape == (100, 100)
    assert d[0, 0] == 0 and d.max() > 20


def test_missed_cells_definition():
    y = np.array([[1, 1, 1, 0, 0, 0, 0, 0, 0, 0]])
    where = np.ones_like(y, bool)
    lr = np.array([[10, 9, 1, 2, 3, 4, 5, 6, 7, 8]], float)    # LR ranks cells 0 and 1 at the top
    cnn = np.array([[10, 1, 9, 2, 3, 4, 5, 6, 7, 8]], float)   # the CNN ranks cell 1 near the bottom
    missed, aux = cf.missed_cells(cnn, lr, y, where)
    assert missed.tolist() == [[False, True] + [False] * 8]
    assert aux["both"][0, 0] and aux["flooded"].sum() == 3
    assert cf.rescued(lr, missed, aux["scored"]) == 1.0
    assert cf.rescued(cnn, missed, aux["scored"]) == 0.0


def test_jitter_zero_amount_is_identity_and_otherwise_changes_only_the_chosen_features():
    x = torch.randn(4, 8, 8)
    mean, std = np.array([1.0, 2.0, 3.0, 4.0]), np.array([1.0, 2.0, 1.0, 0.5])
    g = torch.Generator().manual_seed(0)
    assert torch.allclose(cf.jitter(x, [0, 2], mean, std, g, amount=0.0), x)
    j = cf.jitter(x, [0, 2], mean, std, g, amount=0.1)
    assert torch.equal(j[1], x[1]) and torch.equal(j[3], x[3])
    assert not torch.equal(j[0], x[0])


@pytest.mark.parametrize("mode", ["plain", "residual", "distil", "augment"])
def test_train_variant_runs_on_a_tiny_case(mode):
    rng = np.random.default_rng(0)
    x = rng.normal(size=(4, 40, 40)).astype(np.float32)
    y = (x[0] > 0.5).astype(np.int8)
    m = cf.train_variant(mode, x, y, DEV, 0, logreg=_logreg(), l2=0.1, lam=0.5, jitter_idx=[0, 1],
                         mean=np.zeros(4), std=np.ones(4), epochs=1, steps=2, batch=2, patch=32)
    p = cf.predict_weighted([m], x, DEV, tile=32, overlap=16)
    assert p.shape == (40, 40) and np.isfinite(p).all()


def _out(rows_by_test):
    names = [n for n, _, _ in cf.TESTS[:cf.MEAN_OVER]]
    out = {"tests": {n: {"label": n, "rows": {k: {"auc": v[i], "top20": t20[i], "top10": 0.1, "ap": 0.1,
                                                   "rescued_top20": 0.5}
                                              for k, (v, t20) in rows_by_test.items()}}
                     for i, n in enumerate(names)}, "mean_over": names}
    out["summary"] = cf.summarize(out)
    return out


def test_decision_rule():
    ref = [0.80] * 6
    good = [0.82] * 6
    out = _out({"Ensemble 50/50 (sekarang)": (ref, [0.4] * 6), "b residual": (good, [0.42] * 6),
                "c maks rank": ([0.79] * 6, [0.4] * 6)})
    d = cf.decide(out, overlap_helps=False)
    assert d["candidate"] == "b residual" and d["replace"]
    # one test drops by more than 0.02 -> keep the main model
    bad = [0.86, 0.86, 0.86, 0.86, 0.86, 0.77]
    out = _out({"Ensemble 50/50 (sekarang)": (ref, [0.4] * 6), "b residual": (bad, [0.42] * 6)})
    assert not cf.decide(out, overlap_helps=False)["replace"]
    # mean top 20% drops -> keep
    out = _out({"Ensemble 50/50 (sekarang)": (ref, [0.4] * 6), "b residual": (good, [0.39] * 6)})
    assert not cf.decide(out, overlap_helps=False)["replace"]
    # gain below 0.01 -> keep
    out = _out({"Ensemble 50/50 (sekarang)": (ref, [0.4] * 6), "b residual": ([0.805] * 6, [0.42] * 6)})
    assert not cf.decide(out, overlap_helps=False)["replace"]
