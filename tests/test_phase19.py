"""Phase 19: event list, tile window, tar reading and summary for Kuro Siwo. No downloads or checkpoints."""

import io
import json
import pickle
import sys
import tarfile
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts"))
import phase19_kurosiwo as P  # noqa: E402


def test_event_list():
    d = json.loads(P.LIST.read_text(encoding="utf-8"))
    acts = [e["act"] for e in d["events"]]
    assert len(acts) == len(set(acts)) >= 20
    assert not set(map(str, acts)) & set(d["excluded"]) and "205" in d["excluded"]     # Sri Lanka 2017 is training data
    for e in d["events"]:
        assert e["flood_km2"] >= 2 and all(0 <= c < P.N and 0 <= r < P.N for c, r, *_ in e["tiles"])


def test_window_has_the_most_flood():
    w, s = P.best_window({(0, 0): 5.0, (10, 10): 4.0, (11, 10): 4.0}, n=2)
    assert s == 8.0 and w[0] <= 10 and w[0] + 1 >= 11


def test_tar_members_stop_at_a_cut_file():
    b = io.BytesIO()
    with tarfile.open(fileobj=b, mode="w", format=tarfile.USTAR_FORMAT) as t:
        for n, k in (("0.a.npy", 700), ("0.b.npy", 900)):
            i = tarfile.TarInfo(n)
            i.size = k
            t.addfile(i, io.BytesIO(bytes(k)))
    got = list(P.members(b.getvalue()[:512 + 1024 + 512 + 100]))
    assert [(n, len(d)) for n, _, d in got] == [("0.a.npy", 700)]


def test_index_cannot_run_code():
    with pytest.raises(pickle.UnpicklingError):
        P.SafeUnpickler(io.BytesIO(pickle.dumps(Path("x")))).load()


def test_resize_keeps_the_picture():
    a = np.zeros((1, 100, 100), np.float32)
    a[:, :50] = 1
    small = P.resize(a, (70, 70), "average")
    assert small.shape == (1, 70, 70) and small[0, 0, 0] == 1 and small[0, -1, 0] == 0
    assert (P.resize(small[0], (100, 100), "nearest")[0, :48] == 1).all()


def test_summary_pairs_events():
    rows = [{"act": a, "climate": "Tropical", "official_test": a == 1, "model": m, "iou": v, "f1": v, "precision": v, "recall": v, "flood_recall": v,
             "tp": 1, "fp": 1, "fn": 0} for a in (1, 2) for m, v in (("U-Net (new)", 0.5 + a / 10), ("Otsu", 0.3))]
    s = P.summary(pd.DataFrame(rows)).set_index("model")
    assert s.loc["Otsu", "ours_minus"] == pytest.approx(0.35) and s.loc["Otsu", "ours_wins"] == 2
    assert s.loc["U-Net (new)", "iou_official10"] == pytest.approx(0.6)
