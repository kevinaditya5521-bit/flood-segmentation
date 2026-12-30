"""The website's two radar models (src/radar_model.py)."""

import json
from pathlib import Path

import numpy as np
import pytest
import torch

from src import radar_model as rm

REPO = Path(__file__).resolve().parents[1]


def test_eight_views_undo_themselves():
    class First(torch.nn.Module):
        def forward(self, x):
            return x[:, :1]

    x = torch.randn(1, 2, 8, 8)
    y = rm.EightViews(First())(x)
    y = y[0] if isinstance(y, tuple) else y
    assert y.shape[-2:] == (8, 8) and torch.isfinite(y).all()
    # averaging the eight un-rotated views of an identity model must keep the highest pixel where it was
    assert int(y.flatten().argmax()) == int(x[:, :1].flatten().argmax())


def test_thresholds_come_from_validation():
    exps = json.loads((REPO / "configs" / "radar_model_scores.json").read_text(encoding="utf-8"))["methods"]
    assert {m["id"] for m in exps} >= set(rm.MODELS)
    assert {k: rm.config(k)["threshold"] for k in rm.MODELS} == {"unet_radar": 0.42, "segformer_radar": 0.56}


def test_region_cache_is_separate_from_the_first_unet():
    from src import region as rg
    assert rg.CACHE_ROOT == REPO / "outputs" / "regions_unet"      # maps of the first U-Net stay untouched


FT = REPO / "outputs" / "radar_optimal" / "final_test.json"


@pytest.mark.skipif(not FT.exists(), reason="Kaggle results not on this machine")
def test_site_chip_scores_are_those_of_the_final_test():
    tests = json.loads(FT.read_text(encoding="utf-8"))["experiments"]
    a = REPO / "app" / "static" / "assets"
    chips = json.loads((a / "chips.json").read_text(encoding="utf-8"))
    unseen = json.loads((a / "unseen_chips.json").read_text(encoding="utf-8"))
    for exp, m in rm.MODELS.items():
        per = tests[m["tag"]]["per_chip"]
        for c in chips + unseen["chips"]:
            tp, fp, fn = per[c["id"]]
            assert (c["iou"][exp] is None) if tp + fp + fn == 0 else c["iou"][exp] == pytest.approx(tp / (tp + fp + fn))
    tot = np.sum([tests[rm.MODELS["unet_radar"]["tag"]]["per_chip"][c["id"]] for c in chips], axis=0)
    assert unseen["groups"]["Test"]["iou"] == pytest.approx(tot[0] / tot.sum())
