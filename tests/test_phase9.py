"""Phase 9 helpers: radar model choice for the case studies, separate output folders, mask IoU."""

import importlib.util
from pathlib import Path

import numpy as np
import pytest

REPO = Path(__file__).resolve().parents[1]


def _load(name):
    spec = importlib.util.spec_from_file_location(name, REPO / "scripts" / f"{name}.py")
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


def test_radar_model_runs_and_mask_suffix():
    cs = _load("run_case_study")
    runs, suffix = cs.s1_model("e6_segformer_s1")
    assert runs == [f"outputs/e6_segformer_s1_s{s}" for s in (42, 0, 1)] and suffix == "e6_s1"
    assert cs.s1_model("e1_unet_s1") == (cs.S1_RUNS, "e1_s1")   # E1 keeps its file names
    with pytest.raises(ValueError):
        cs.s1_model("e2_unet_s2")


def test_other_radar_models_never_write_into_the_e1_folder():
    cs = _load("run_case_study")
    assert cs.default_out("kalsel_2021", "e1_unet_s1") == REPO / "outputs" / "kalsel_2021"
    assert cs.default_out("kalsel_2021", "e6_segformer_s1") == REPO / "outputs" / "kalsel_2021_e6"
    assert cs.default_out("kalsel_2021", "e7_deeplab_s1") == REPO / "outputs" / "kalsel_2021_e7"
    assert cs.default_out("kalsel_2021", "unet_radar") == REPO / "outputs" / "web_unet" / "kalsel_2021"
    assert cs.s1_model("unet_radar")[1] == "unet"


def test_mask_iou_ignores_nodata():
    p9 = _load("phase9_regions")
    nd = p9.MASK_NODATA
    a = np.array([1, 1, 0, 0, nd, 1], np.uint8)
    b = np.array([1, 0, 1, 0, 1, nd], np.uint8)
    assert p9.mask_iou(a, b) == pytest.approx(1 / 3)
    assert np.isnan(p9.mask_iou(np.zeros(3, np.uint8), np.zeros(3, np.uint8)))
    assert p9.OUT == REPO / "outputs" / "phase9_regions"   # never the website's outputs/regions/
