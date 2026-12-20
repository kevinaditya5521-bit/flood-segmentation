"""Phase 12: the never-seen chips are served by the same chip API, and their list never overlaps our splits."""

import json
from pathlib import Path

import pytest

REPO = Path(__file__).resolve().parents[1]
LIST = REPO / "app" / "static" / "assets" / "unseen_chips.json"


@pytest.mark.skipif(not LIST.exists(), reason="no never-seen chip list built")
def test_unseen_list_has_no_overlap_with_our_splits_and_the_four_examples():
    import sys
    sys.path.insert(0, str(REPO / "scripts"))
    from fetch_subset import chip_ids_from_split
    ours = set()
    for f in (REPO / "data" / "work" / "splits").glob("*.csv"):
        ours |= set(chip_ids_from_split(f.read_bytes()))
    d = json.loads(LIST.read_text(encoding="utf-8"))
    ids = [c["id"] for c in d["chips"]]
    assert len(ids) == len(set(ids)) == 45 and not (set(ids) & ours)
    assert sum(c["group"] == "bolivia" for c in d["chips"]) == 15
    js = (REPO / "app" / "static" / "app.js").read_text(encoding="utf-8")
    for cid in ("Bolivia_129334", "Bolivia_60373", "Ghana_866994", "Paraguay_36015"):
        assert cid in ids and f'"{cid}"' in js


def test_server_scores_report_false_water_share():
    import numpy as np
    from app.server import _scores
    s = _scores(np.array([[1, 0, 0, 0]], np.uint8), np.array([[0, 0, 0, 0]], np.int16))
    assert s["fp"] == 1 and s["tn"] == 3 and abs(s["false_water_frac"] - 0.25) < 1e-9
