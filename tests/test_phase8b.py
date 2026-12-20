"""Phase 8b script: scores per map on standard and lowland cells, and skipping of events with missing inputs."""

import importlib.util
from pathlib import Path

import numpy as np

SPEC = importlib.util.spec_from_file_location("phase8b", Path(__file__).resolve().parents[1] / "scripts" / "phase8b_kalimantan.py")
p8b = importlib.util.module_from_spec(SPEC)
SPEC.loader.exec_module(p8b)


def test_score_all_standard_and_lowland():
    rng = np.random.default_rng(0)
    hand = np.where(np.arange(400).reshape(20, 20) < 200, 5.0, 40.0).astype(np.float32)
    c = {"features": hand[None], "names": ["hand"], "valid": np.ones((20, 20), bool),
         "y": (rng.random((20, 20)) < 0.3).astype(np.int8)}
    perfect = c["y"].astype(np.float32) + 0.01 * rng.random((20, 20)).astype(np.float32)
    s = p8b.score_all({"m": perfect}, c)["m"]
    assert s["standard"]["auc"] > 0.99 and s["lowland"]["auc"] > 0.99
    assert s["lowland"]["n_cells"] == 200 and s["standard"]["n_cells"] == 400


def test_missing_inputs_names_the_files():
    assert p8b.missing_inputs("no_such_event") == ["no_such_event_terrain30m.tif", "no_such_event_jrc.tif"]
