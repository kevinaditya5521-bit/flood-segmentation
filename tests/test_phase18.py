"""Phase 18: the fixed MMFlood event list and the per-event summary. No checkpoints or scenes needed."""

import json
import sys
from pathlib import Path

import pandas as pd
import pytest

REPO = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO / "scripts"))
import phase18_mmflood26 as P  # noqa: E402


def test_event_list():
    d = json.loads(P.LIST.read_text(encoding="utf-8"))
    codes = [e["emsr"] for e in d["events"]]
    assert len(codes) == len(set(codes)) == 26
    assert "EMSR388" not in codes and "EMSR388" in d["excluded"]      # the Spanish flood is in the training data
    assert all(e["ems_km2"] >= 2 and e["scene"].startswith(e["emsr"]) for e in d["events"])


def test_summary_counts_every_event_once(tmp_path, monkeypatch):
    monkeypatch.setattr(P, "OUT", tmp_path)
    rows = []
    for scene, hydro, n in (("a", True, 1000), ("b", False, 1)):      # one huge and one tiny event
        for m, iou in (("E1 (old U-Net)", 0.2), ("U-Net (new)", 0.8 if scene == "a" else 0.4)):
            rows.append({"scene": scene, "hydro": hydro, "model": m, "iou": iou, "f1": iou, "precision": iou, "recall": iou,
                         "iou_nosea": iou, "tp": n, "fp": n, "fn": 0})
    s = P.summary(pd.DataFrame(rows)).set_index("model")
    assert s.index[0] == "U-Net (new)" and s.loc["U-Net (new)", "iou"] == pytest.approx(0.6)
    assert s.loc["U-Net (new)", "iou_with_hydro"] == pytest.approx(0.8)
    assert s.loc["E1 (old U-Net)", "minus_e1_lo"] == s.loc["E1 (old U-Net)", "minus_e1_hi"] == 0
    assert (tmp_path / "mmflood26_summary.csv").exists()
