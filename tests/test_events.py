"""Flood events (src/events.py, /api/events, /api/pair): radar-pair checks, saving and deleting, area matching,
and their use in "Test your own area"."""

import json
import time
from pathlib import Path

import numpy as np
import pytest
import rasterio
import torch
from rasterio.transform import from_origin

from src import events as ev
from src import own_area as oa
from src.gee.export_indonesia import METERS_PER_DEGREE
from src.predict import MASK_NODATA

REPO = Path(__file__).resolve().parents[1]
DEG10 = 10 / METERS_PER_DEGREE
N = 96
LON0, LAT0 = 110.0, -6.0


def _write(path, arr, transform, crs="EPSG:4326"):
    arr = np.asarray(arr)
    with rasterio.open(path, "w", driver="GTiff", width=arr.shape[2], height=arr.shape[1], count=arr.shape[0],
                       dtype=arr.dtype, crs=crs, transform=transform) as dst:
        dst.write(arr)
    return path


def _s1(wet_cols, n=N):
    s1 = np.full((2, n, n), -8.0, np.float32)
    s1[:, :, :wet_cols] = -25.0
    return s1


def fake_water_mask(loaded, s1_path, batch_size=4, lock=None):
    with rasterio.open(s1_path) as src:
        return (src.read(2) < -18).astype(np.uint8)


@pytest.fixture
def pair(tmp_path):
    t = from_origin(LON0, LAT0, DEG10, DEG10)
    return {"before": _write(tmp_path / "before.tif", _s1(N // 8), t), "during": _write(tmp_path / "during.tif", _s1(N // 2), t),
            "dir": tmp_path, "t": t}


@pytest.fixture
def store(tmp_path, monkeypatch):
    root = tmp_path / "kejadian"
    monkeypatch.setattr(ev, "EVENTS_ROOT", root)
    monkeypatch.setattr(ev, "PENDING", root / "_pending")
    from src import region as rg
    monkeypatch.setattr(rg, "water_mask", fake_water_mask)
    monkeypatch.setattr(rg, "REGIONS_ROOT", tmp_path / "no_regions")   # no prepared area covers the test scenes
    return root


# --------------------------------------------------------------------------- radar pair checks


def test_pair_on_the_same_grid_is_accepted(pair):
    pb, pd = ev.validate_pair(pair["before"], pair["during"])
    assert (pb["width"], pb["height"]) == (N, N)


def test_pair_wrong_bands_crs_and_area(pair):
    one = _write(pair["dir"] / "one.tif", _s1(4)[:1], pair["t"])
    with pytest.raises(oa.InputError) as e:
        ev.validate_pair(one, pair["during"])
    assert e.value.code == "s1_bands" and e.value.params["what"] == "radar before"
    utm = _write(pair["dir"] / "utm.tif", _s1(4), from_origin(400000, 9300000, 10, 10), crs="EPSG:32749")
    with pytest.raises(oa.InputError) as e:
        ev.validate_pair(pair["before"], utm)
    assert e.value.code == "pair_crs"
    far = _write(pair["dir"] / "far.tif", _s1(4), from_origin(LON0 + 3 * DEG10, LAT0, DEG10, DEG10))   # 3 px off
    with pytest.raises(oa.InputError) as e:
        ev.validate_pair(pair["before"], far)
    assert e.value.code == "pair_area" and e.value.params["px"] == 3.0
    near = _write(pair["dir"] / "near.tif", _s1(4), from_origin(LON0 + DEG10, LAT0, DEG10, DEG10))    # 1 px off: fine
    ev.validate_pair(pair["before"], near)
    coarse = _write(pair["dir"] / "coarse.tif", _s1(4, n=N), from_origin(LON0, LAT0, 2 * DEG10, 2 * DEG10))
    with pytest.raises(oa.InputError) as e:
        ev.validate_pair(pair["before"], coarse)
    assert e.value.code == "pair_res"
    lin = _s1(4)
    lin[:] = 0.05                                   # linear power, not dB
    p = _write(pair["dir"] / "linear.tif", lin, pair["t"])
    ev.validate_pair(pair["before"], p)             # 0.05 is a plausible dB value too: accepted
    lin[:] = 200.0
    p = _write(pair["dir"] / "amp.tif", lin, pair["t"])
    with pytest.raises(oa.InputError) as e:
        ev.validate_pair(pair["before"], p)
    assert e.value.code == "s1_db"


def test_run_pair_change_map_without_aux_data_has_a_note(pair, store):
    pid, pdir = ev.new_pending()
    r = ev.run_pair(pair["before"], pair["during"], None, pdir)
    c = r["arrays"]["change"]
    assert set(np.unique(c)) <= {0, 1, 2}
    assert (c[:, : N // 8] == 1).all() and (c[:, N // 8: N // 2] == 2).all()
    s = r["summary"]
    assert s["notes"][0]["code"] == "no_aux" and not s["hand_filter"] and s["permanent_water"] is None
    assert s["areas"]["new_km2"] > 0 and (pdir / "change.tif").exists()


# --------------------------------------------------------------------------- the event list


def _pending_result(pair):
    pid, pdir = ev.new_pending()
    r = ev.run_pair(pair["before"], pair["during"], None, pdir)
    with rasterio.open(pdir / "change.tif") as src:
        nums, pics = ev.wa_view(r["arrays"]["change"], src.transform, src.crs, r["arrays"]["before"], r["arrays"]["during"])
    ev.save_view(pdir, nums, pics)
    return pid


def test_save_list_view_and_delete(pair, store):
    pid = _pending_result(pair)
    with pytest.raises(oa.InputError) as e:
        ev.save_event(pid, "  ", "2024-01-01", "2024-01-10")
    assert e.value.code == "title_missing"
    with pytest.raises(oa.InputError) as e:
        ev.save_event(pid, "Test flood", "2024-01-10", "2024-01-01")
    assert e.value.code == "date_order"
    saved = ev.save_event(pid, "Test   flood · Jan 2024", "2024-01-01", "2024-01-10")
    assert saved["title"] == "Test flood · Jan 2024" and not saved["builtin"]
    d = store / pid
    assert sorted(p.name for p in d.iterdir()) == ["change.tif", "meta.json", "view"]
    assert not any(p.suffix == ".tif" and "s1" in p.name for p in d.rglob("*"))        # no raw radar kept
    meta = json.loads((d / "meta.json").read_text(encoding="utf-8"))
    assert set(meta) >= {"title", "before_date", "during_date", "bounds", "crs", "areas", "created"}
    ids = [e["id"] for e in ev.list_events()]
    assert pid in ids
    v, files = ev.load_view(d)
    assert set(files) >= {"before", "during", "new", "receded"} and v["new_flood_km2"] > 0
    ev.delete_event(pid)
    assert pid not in [e["id"] for e in ev.list_events()] and not d.exists()
    with pytest.raises(KeyError):
        ev.delete_event(pid)


def test_builtin_events_are_read_only_and_ids_are_not_paths(store):
    with pytest.raises(PermissionError):
        ev.delete_event("demak_w1")
    for bad in ("../outputs", "..\\x", "abc", "0123456789abcdef"):
        with pytest.raises(KeyError):
            ev.event_change(bad)


def test_area_matching_within_one_cell():
    cell = 30 / METERS_PER_DEGREE
    a = [110.45, -7.15, 110.90, -6.70]
    assert ev.matches(a, [x + 0.9 * cell for x in a], cell)
    assert not ev.matches(a, [a[0] + 1.5 * cell, *a[1:]], cell)
    assert not ev.matches(a, [108.35, -6.80, 108.80, -6.35], cell)          # Cirebon vs Demak


def test_web_filters_events_with_the_same_rule():
    js = (REPO / "app" / "static" / "app.js").read_text(encoding="utf-8")
    assert "const sameArea = (a, b, cell) => a && b && a.every((x, i) => Math.abs(x - b[i]) <= cell + 1e-9);" in js
    assert "different area" in js and "same_event" in js


BUILTIN_HERE = all(Path(e["change"]).exists() for e in ev.BUILTIN)


@pytest.mark.skipif(not BUILTIN_HERE, reason="built-in change maps not on this machine")
def test_builtin_events_match_their_feature_stacks():
    feats = {"demak": oa.EXAMPLES / "demak_features_30m.tif", "brebes": oa.EXAMPLES / "brebes_features_30m.tif"}
    evs = {e["id"]: e for e in ev.list_events(Path("no_user_events"))}
    assert len(evs) == 6 and all(e["builtin"] for e in evs.values())
    assert round(evs["demak_w1"]["areas"]["new_km2"], 1) == 87.9          # the case study's new flood water
    for name, p in feats.items():
        with rasterio.open(p) as src:
            fb, cell = ev.bounds_of(src.profile), abs(src.transform.a)
        ok = {i for i, e in evs.items() if ev.matches(e["bounds"], fb, cell)}
        assert ok == ({"demak_w1", "demak_w2_16mar"} if name == "demak" else {"brebes_2024_02"})


# --------------------------------------------------------------------------- API


@pytest.fixture
def client(store, monkeypatch, tmp_path):
    from fastapi.testclient import TestClient

    import app.server as srv

    monkeypatch.setattr(srv, "get_models", lambda exp: None)
    monkeypatch.setattr(oa, "JOBS", tmp_path / "jobs")
    return TestClient(srv.app), srv


def _wait(client, job):
    for _ in range(400):
        j = client.get(f"/api/own/job/{job}").json()
        if j["state"] in ("done", "error"):
            return j
        time.sleep(0.05)
    raise AssertionError("job did not finish")


def test_api_pair_save_view_delete(pair, client):
    c, _ = client
    up = {k: (f"{k}.tif", Path(pair[k]).read_bytes(), "image/tiff") for k in ("before", "during")}
    r = c.post("/api/pair/run", data={"title": "", "before_date": "2024-01-01", "during_date": "2024-01-10"}, files=up)
    j = _wait(c, r.json()["job"])
    assert j["state"] == "error" and j["error_code"] == "title_missing"
    r = c.post("/api/pair/run", data={"title": "Test flood", "before_date": "2024-01-01", "during_date": "2024-01-10"}, files=up)
    j = _wait(c, r.json()["job"])
    assert j["state"] == "done", j
    res = j["result"]
    assert set(res["view"]["images"]) >= {"before", "during", "new", "receded", "radar", "radar_before"}
    assert res["view"]["new_flood_km2"] == pytest.approx(res["areas"]["new_km2"])
    s = c.post("/api/events/save", json={"pending": res["pending"], "title": "Test flood", "before_date": "2024-01-01",
                                         "during_date": "2024-01-10"})
    assert s.status_code == 200
    eid = s.json()["id"]
    assert eid in [e["id"] for e in c.get("/api/events").json()]
    v = c.get(f"/api/events/{eid}/view").json()
    assert v["view"]["images"]["new"].startswith("data:image/png")
    assert c.delete("/api/events/demak_w1").status_code in (403, 404)
    assert c.delete(f"/api/events/{eid}").status_code == 200
    assert c.get(f"/api/events/{eid}/view").status_code == 404


def test_api_own_run_refuses_the_same_event_for_training_and_scoring(client):
    c, _ = client
    r = c.post("/api/own/run", data={"mode": "history", "features_example": "demak_features_30m.tif",
                                     "train_event": "demak_w1", "test_event": "demak_w1"})
    j = _wait(c, r.json()["job"])
    assert j["state"] == "error" and j["error_code"] == "same_event"
    r = c.post("/api/own/run", data={"mode": "new", "features_example": "demak_features_30m.tif", "test_event": "nope"})
    assert r.status_code == 404


# --------------------------------------------------------------------------- the real Demak pair (case study)

DEMAK = REPO / "data" / "indonesia" / "demak_2024"


@pytest.mark.skipif(not (DEMAK / "demak_2024_during_s1.tif").exists() or not torch.cuda.is_available()
                    or not (REPO / "outputs" / "e1_unet_s1_s0" / "best.pt").exists(),
                    reason="Demak scenes, E1 checkpoints or a GPU not on this machine")
def test_demak_pair_matches_the_case_study(tmp_path):
    from src.predict import load_runs

    loaded = load_runs([REPO / "outputs" / f"e1_unet_s1_s{s}" for s in (42, 0, 1)], torch.device("cuda"))
    t0 = time.perf_counter()
    r = ev.run_pair(DEMAK / "demak_2024_before_s1.tif", DEMAK / "demak_2024_during_s1.tif", loaded, tmp_path)
    s = r["summary"]
    assert s["covering_area"] == "demak_2024" and s["hand_filter"] and s["permanent_water"].startswith("JRC")
    # case study: 87.9 km² new flood water (E1 + JRC); the HAND filter then drops about 0.2 km²
    assert s["areas"]["new_km2"] + s["areas"]["removed_by_hand_km2"] == pytest.approx(87.9, abs=0.1)
    assert s["areas"]["new_km2"] == pytest.approx(87.9, abs=0.5)
    assert time.perf_counter() - t0 < 120
