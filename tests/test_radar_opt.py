"""Radar-only training kit (training/radar_optimal): no leakage, sane losses and noise, notebook in sync. No network."""

import importlib.util
import json
from pathlib import Path

import numpy as np
import pytest
import torch

KIT = Path(__file__).resolve().parents[1] / "training" / "radar_optimal"


def load(name):
    spec = importlib.util.spec_from_file_location(name, KIT / f"{name}.py")
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


R = load("radar_opt")


def test_groups_do_not_leak():
    off = {"train": ["A_1", "A_2", R.UNSEEN30[0]], "valid": ["B_1", R.UNSEEN30[1]], "test": list(R.TEST30) + ["C_1"],
           "bolivia": ["Bolivia_1"]}
    g = R.make_groups(off)
    assert g["train"] == ["A_1", "A_2"] and g["valid"] == ["B_1"]
    assert {"Bolivia_1", *R.UNSEEN30, *R.TEST30} <= set(g["test"])
    assert len(set(R.UNSEEN30)) == 30 and len(set(R.TEST30)) == 30 and not set(R.UNSEEN30) & set(R.TEST30)


def test_overlap_ignores_touching_chips():
    assert R.overlaps((0, 0, 1, 1), (0.5, 0.5, 2, 2))
    assert not R.overlaps((0, 0, 1, 1), (1, 0, 2, 1))


@pytest.mark.parametrize("kind", ["bce_dice", "focal_tversky", "lovasz"])
def test_losses(kind):
    y = torch.zeros(2, 32, 32, dtype=torch.long)
    y[:, :10] = 1
    y[:, 20:] = -1
    good = torch.where(y == 1, 8.0, -8.0)[:, None]
    assert R.loss_fn(kind, good, y) < 0.02 < R.loss_fn(kind, -good, y)
    other = good.clone()
    other[:, :, 20:] = 99.0                                   # NoData must not matter
    assert torch.allclose(R.loss_fn(kind, good, y), R.loss_fn(kind, other, y))
    z = torch.zeros(2, 1, 32, 32, requires_grad=True)
    for t in (y, torch.full_like(y, -1), torch.zeros_like(y)):  # also nothing labelled, and no water at all
        R.loss_fn(kind, z, t).backward()
        assert torch.isfinite(z.grad).all()


def test_focal_tversky_punishes_missed_water_more():
    y = torch.zeros(1, 40, 40, dtype=torch.long)
    y[:, :20] = 1
    base = torch.where(y == 1, 6.0, -6.0)[:, None]
    miss, false = base.clone(), base.clone()
    miss[:, :, 15:20], false[:, :, 20:25] = -6.0, 6.0
    assert R.loss_fn("focal_tversky", miss, y) > R.loss_fn("focal_tversky", false, y)


def test_lovasz_matches_library():
    import segmentation_models_pytorch as smp
    torch.manual_seed(0)
    z, y = torch.randn(1, 1, 16, 16), torch.randint(0, 2, (1, 16, 16))
    ref = smp.losses.LovaszLoss("binary", per_image=False)(z, y)
    assert torch.allclose(R.lovasz(z.flatten(), y.flatten().float()), ref, atol=1e-5)


def test_crops_and_noise(tmp_path):
    x = np.full((2, 2, R.SIZE, R.SIZE), -15, np.float16)
    x[:, :, :100] = np.nan
    y = np.zeros((2, R.SIZE, R.SIZE), np.int8)
    y[:, :100] = -1
    y[1, 300:340, 300:340] = 1
    np.save(tmp_path / "t_x.npy", x); np.save(tmp_path / "t_y.npy", y)
    (tmp_path / "t.json").write_text(json.dumps({"ids": ["a", "b"]}))
    g = R.Group(tmp_path, "t")
    assert g.wet == [1]
    for radar in (False, True):
        a, b = g.crops(12, radar, np.random.default_rng(0))
        assert a.shape == (12, 2, R.CROP, R.CROP) and set(b.unique().tolist()) <= {-1, 0, 1}
        assert torch.equal(torch.isnan(a[:, 0]), b == -1)      # image and label stay aligned
    assert all((b[k] == 1).any() for k in range(0, 12, 2))
    n = R.normalise(R.radar_noise(a))
    assert torch.isfinite(n).all()


def test_flip_average_is_undone():
    class Identity(torch.nn.Module):
        def forward(self, x):
            return x[:, :1]
    x = torch.randn(1, 2, 32, 32) * 5 - 12
    net = Identity().to(R.DEV)
    assert torch.allclose(R.probs(net, x.to(R.DEV), tta=True), R.probs(net, x.to(R.DEV)), atol=2e-3)


def test_final_needs_finished_search(tmp_path):
    (tmp_path / "search.json").write_text(json.dumps({"finished": False}))
    with pytest.raises(SystemExit):
        R.final(tmp_path, tmp_path, R.SMOKE)


def test_segformer_is_tried_and_fits_radar():
    assert "segformer" in dict(R.STEPS)["arch"]
    net = R.build("segformer", None).eval()
    assert net(torch.zeros(1, 2, 64, 64)).shape == (1, 1, 64, 64)


def test_f1_matches_iou():
    s = R.score(60, 20, 20)
    assert s["iou"] == pytest.approx(0.6) and s["f1"] == pytest.approx(0.75)
    assert R.score(0, 0, 0)["f1"] == 0


def test_table_keeps_every_experiment_and_the_validation_winner():
    a, b = dict(R.START), {**R.START, "aug": "radar"}
    log = [{"step": "start", "try": "start", "cfg": a, "tag": R.tag(a), "valid_iou": 0.60, "std": 0.01, "kept": True},
           {"step": "aug", "try": "radar_aug", "cfg": b, "tag": R.tag(b), "valid_iou": 0.55, "std": 0.01, "kept": False}]
    reps = {R.tag(a): {g: R.score(5, 3, 3) for g in ("valid", "test128")}, R.tag(b): {g: R.score(9, 1, 1) for g in ("valid", "test128")}}
    rows = R.table(log, reps, R.tag(a))
    assert [r["experiment"] for r in rows] == ["start", "radar_aug"]
    assert [r["final_model"] for r in rows] == ["yes", "no"]          # a better test score does not change the winner
    assert rows[1]["test128_iou"] == pytest.approx(9 / 11, abs=1e-4) and rows[1]["unseen45_iou"] == ""


def test_notebook_holds_the_same_code():
    nb = json.loads((KIT / "radar_optimal_kaggle.ipynb").read_text(encoding="utf-8"))
    cells = ["".join(c["source"]) for c in nb["cells"]]
    code = next(c for c in cells if c.startswith("%%writefile radar_opt.py\n"))
    assert code.split("\n", 1)[1].strip() == (KIT / "radar_opt.py").read_text(encoding="utf-8").strip()
