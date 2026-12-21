"""'Test your own area' (src/own_area.py, /api/own): file checks, 30 m labels, both paths and the ready-made examples."""

from pathlib import Path

import numpy as np
import pytest
import rasterio
import torch
from rasterio.transform import from_origin

from src import own_area as oa
from src.gee.export_indonesia import METERS_PER_DEGREE
from src.gee.terrain import TERRAIN_BANDS
from src.predict import MASK_NODATA
from src.susceptibility import load_saved_model

REPO = Path(__file__).resolve().parents[1]
DEG10 = 10 / METERS_PER_DEGREE
N30 = 48
N10 = 3 * N30
LON0, LAT0 = 110.0, -6.0
CPU = torch.device("cpu")


def _write(path, arr, transform, names=None, crs="EPSG:4326", nodata=None):
    arr = np.asarray(arr)
    with rasterio.open(path, "w", driver="GTiff", width=arr.shape[2], height=arr.shape[1], count=arr.shape[0],
                       dtype=arr.dtype, crs=crs, transform=transform, nodata=nodata) as dst:
        dst.write(arr)
        if names:
            dst.descriptions = tuple(names)
    return path


def _stack(n=N30, seed=0):
    rng = np.random.default_rng(seed)
    x = np.linspace(0, 1, n)[None, :].repeat(n, 0)
    b = {"elev": 2 + 80 * x + rng.normal(0, 1, (n, n)), "slope": 1 + 10 * x, "hand": 1 + 30 * x,
         "upa": np.where(np.arange(n)[None, :] == n // 3, 500.0, 1.0).repeat(n, 0), "occurrence": np.zeros((n, n))}
    wc = {c: np.zeros((n, n)) for c in TERRAIN_BANDS if c.startswith("wc_")}
    wc["wc_40"][:] = 0.7
    wc["wc_50"][:] = 0.3
    b.update(wc)
    return np.stack([b[k] for k in TERRAIN_BANDS]).astype(np.float32)


def _change(n=N10, wet_cols=None):
    """Change classes: a permanent-water strip, new flood water on the low (west) side, dry elsewhere."""
    c = np.zeros((1, n, n), np.uint8)
    c[0, :, : n // 8] = 1
    c[0, :, n // 8: wet_cols or n // 3] = 2
    c[0, :3, :] = MASK_NODATA
    return c


@pytest.fixture
def files(tmp_path):
    t30 = from_origin(LON0, LAT0, 3 * DEG10, 3 * DEG10)
    t10 = from_origin(LON0, LAT0, DEG10, DEG10)
    return {"features": _write(tmp_path / "features.tif", _stack(), t30, TERRAIN_BANDS),
            "train": _write(tmp_path / "train.tif", _change(), t10),
            "test": _write(tmp_path / "test.tif", _change(wet_cols=N10 // 2), t10),
            "dir": tmp_path, "t30": t30, "t10": t10}


@pytest.fixture(scope="module")
def tiny_bundle(tmp_path_factory):
    """A small saved model standing in for the combined 8-area model."""
    from src.susceptibility import derive_features, train_saved_model

    raw = _stack(seed=1)
    feats, names, valid = derive_features(raw, list(TERRAIN_BANDS))
    y = (raw[0] < 30).astype(np.int8)
    d = tmp_path_factory.mktemp("combined")
    train_saved_model({"features": feats, "names": names, "valid": valid, "labels": {"wave1": y}, "event": "x"}, d,
                      seeds=(0,), epochs=1, steps=2, device=CPU, log=lambda *_: None)
    return load_saved_model(d, CPU)


# --------------------------------------------------------------------------- format checks


def test_valid_files_load_on_one_grid(files):
    case = oa.load_inputs(files["features"], {"train": files["train"], "test": files["test"]})
    assert case["shape"] == (N30, N30)
    assert case["names"][3:5] == ["log_upa", "dist_river_km"]           # derived with the training code
    assert set(np.unique(case["labels"]["train"])) <= {-1, 0, 1}
    assert not case["notes"]


def test_missing_band_is_named(files):
    a = _stack()
    keep = [i for i, n in enumerate(TERRAIN_BANDS) if n != "wc_95"]
    p = _write(files["dir"] / "f13.tif", a[keep], files["t30"], [TERRAIN_BANDS[i] for i in keep])
    with pytest.raises(oa.InputError, match="13 bands, expected 14; missing: wc_95") as e:
        oa.validate_features(p)
    assert e.value.code == "band_count_missing" and e.value.params["missing"] == "wc_95"


def test_wrong_band_order_and_wrong_name(files):
    names = list(TERRAIN_BANDS)
    names[0], names[1] = names[1], names[0]
    p = _write(files["dir"] / "swap.tif", _stack(), files["t30"], names)
    with pytest.raises(oa.InputError, match="band 1 is slope, expected elev") as e:
        oa.validate_features(p)
    assert e.value.code == "band_order"
    names = list(TERRAIN_BANDS)
    names[2] = "height"
    p = _write(files["dir"] / "rename.tif", _stack(), files["t30"], names)
    with pytest.raises(oa.InputError, match="missing: hand") as e:
        oa.validate_features(p)
    assert e.value.code == "band_missing" and e.value.params["extra"] == "height"


def test_unnamed_bands_are_read_in_order_with_a_note(files):
    p = _write(files["dir"] / "noname.tif", _stack(), files["t30"])
    _, names, _, notes = oa.validate_features(p)
    assert names == list(TERRAIN_BANDS) and notes[0]["code"] == "unnamed"


def test_wrong_crs_and_resolution(files):
    utm = from_origin(400000, 9300000, 30, 30)
    p = _write(files["dir"] / "utm.tif", _stack(), utm, TERRAIN_BANDS, crs="EPSG:32749")
    with pytest.raises(oa.InputError, match="CRS is EPSG:32749; it must be EPSG:4326") as e:
        oa.validate_features(p)
    assert e.value.code == "crs"
    p = _write(files["dir"] / "coarse.tif", _stack(), from_origin(LON0, LAT0, 9 * DEG10, 9 * DEG10), TERRAIN_BANDS)
    with pytest.raises(oa.InputError, match="about 90 m") as e:
        oa.validate_features(p)
    assert e.value.code == "res"
    # a 30 m change map instead of 10 m
    p = _write(files["dir"] / "c30.tif", _change(N30), files["t30"])
    with pytest.raises(oa.InputError, match="it must be about 10 m"):
        oa.load_inputs(files["features"], {"train": p, "test": None})


def test_area_must_match_within_one_cell(files):
    # shifted by 2 cells (60 m): rejected; by 1 cell (30 m): accepted and resampled
    shifted = from_origin(LON0 + 6 * DEG10, LAT0, DEG10, DEG10)
    p = _write(files["dir"] / "shift2.tif", _change(), shifted)
    with pytest.raises(oa.InputError, match="covers a different area") as e:
        oa.load_inputs(files["features"], {"train": p, "test": None})
    assert e.value.code == "bounds" and e.value.params["cells"] == 2.0
    ok = _write(files["dir"] / "shift1.tif", _change(), from_origin(LON0 + 3 * DEG10, LAT0, DEG10, DEG10))
    case = oa.load_inputs(files["features"], {"train": ok, "test": None})
    assert case["notes"][0]["code"] == "resampled"


def test_change_map_values_and_bands(files):
    bad = _change()
    bad[0, 10, 10] = 7
    p = _write(files["dir"] / "bad.tif", bad, files["t10"])
    with pytest.raises(oa.InputError, match="values \\[7\\]") as e:
        oa.load_inputs(files["features"], {"train": p, "test": None})
    assert e.value.code == "change_values"
    p = _write(files["dir"] / "two.tif", np.concatenate([_change(), _change()]), files["t10"])
    with pytest.raises(oa.InputError, match="2 bands, expected 1"):
        oa.load_inputs(files["features"], {"train": p, "test": None})


def test_size_limits(files, monkeypatch):
    monkeypatch.setattr(oa, "FEATURES_MAX_MB", 0.001)
    with pytest.raises(oa.InputError, match="the limit is 0 MB") as e:
        oa.validate_features(files["features"])
    assert e.value.code == "size"


# --------------------------------------------------------------------------- 30 m labels


def test_change_labels_follow_the_training_rule():
    c = np.zeros((6, 9), np.uint8)
    c[0:3, 0:3] = 2                       # all new water -> flooded
    c[0:3, 3:6] = [[2, 2, 0], [2, 2, 0], [0, 0, 0]]   # 4 of 9 new -> not flooded
    c[0:3, 6:9] = [[2, 2, 2], [2, 2, 0], [0, 0, 0]]   # 5 of 9 -> flooded
    c[3:6, 0:3] = 1                       # water already there -> ignored
    c[3:6, 3:6] = 3                       # receded -> ignored
    c[3:6, 6:9] = MASK_NODATA             # no data -> ignored
    assert oa.change_labels(c).tolist() == [[1, 0, 1], [-1, -1, -1]]


DEMAK_W1 = REPO / "outputs" / "indonesia" / "demak_2024" / "demak_2024_wave1_change.tif"


@pytest.mark.skipif(not DEMAK_W1.exists(), reason="Demak case-study outputs not on this machine")
def test_demak_wave1_labels_match_the_main_model():
    with rasterio.open(DEMAK_W1) as src:
        y = oa.change_labels(src.read(1))
    assert int((y == 1).sum()) == 96_075        # outputs/susceptibility_model/model.json label_counts.flooded


# --------------------------------------------------------------------------- both paths (tiny models)


def test_new_area_path_scores_with_a_test_map(files, tiny_bundle):
    r = oa.run("new", files["features"], test_change=files["test"], combined=tiny_bundle, device=CPU)
    s = r["summary"]
    assert s["model"]["kind"] == "combined" and set(s["scores"]) == {"cnn", "logreg", "ensemble"}
    land = s["land_cells"]
    assert abs(s["zone_cells"]["ensemble"] - 0.2 * land) <= 0.01 * land + 2
    assert 0 <= s["scores"]["ensemble"]["auc"] <= 1
    # without a test map: maps but no scores
    r = oa.run("new", files["features"], combined=tiny_bundle, device=CPU)
    assert r["summary"]["scores"] is None and r["arrays"]["ranks"]["ensemble"].shape == (N30, N30)


def test_history_path_trains_here_and_compares(files, tiny_bundle, tmp_path):
    r = oa.run("history", files["features"], files["train"], files["test"], combined=tiny_bundle,
               out_dir=tmp_path / "m", device=CPU, seeds=(0, 1, 2), epochs=1, steps=2, budget_s=0.0)
    s = r["summary"]
    assert s["model"]["kind"] == "history"
    assert s["model"]["cnn_seeds"] == [0] and s["model"]["seeds_cut"]       # 3 seeds over budget -> 1 seed
    assert s["compare"]["label"] == "Combined model, 8 areas" and s["compare"]["scores"]["ensemble"]["auc"] >= 0
    with pytest.raises(oa.InputError) as e:
        oa.run("history", files["features"], None, files["test"], combined=tiny_bundle, device=CPU)
    assert e.value.code == "need_train"


def test_history_path_needs_flooded_cells(files, tiny_bundle, tmp_path):
    dry = _change(wet_cols=N10 // 8)                                           # no new water at all
    p = _write(files["dir"] / "dry.tif", dry, files["t10"])
    with pytest.raises(oa.InputError) as e:
        oa.run("history", files["features"], p, None, combined=tiny_bundle, out_dir=tmp_path / "m", device=CPU)
    assert e.value.code == "no_flood_train"


# --------------------------------------------------------------------------- ready-made examples (real data)

EX = oa.EXAMPLES
COMBINED = REPO / "outputs" / "susceptibility_experiments" / "train_all_regions" / "model.json"
needs_examples = pytest.mark.skipif(not (EX / "brebes_features_30m.tif").exists() or not COMBINED.exists(),
                                    reason="example files (scripts/make_own_area_examples.py) or models not here")


@pytest.fixture(scope="module")
def combined():
    dev = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    return load_saved_model(COMBINED.parent, dev), dev


@needs_examples
def test_new_area_examples_match_the_final_test(combined):
    bundle, dev = combined
    auc = {}
    for a in ("brebes", "ngawi", "ngawi2019"):
        s = oa.run("new", EX / f"{a}_features_30m.tif", test_change=EX / f"{a}_flood_change_10m.tif", combined=bundle,
                   device=dev)["summary"]
        auc[a] = s["scores"]["ensemble"]["auc"]
    # docs/findings.md "Uji akhir (holdout)": Ensemble (all areas) 0.854, 0.913 (2025), 0.884 (2019); mean 0.876
    assert round(auc["brebes"], 3) == 0.854
    assert round(auc["ngawi"], 3) == 0.913
    assert round(auc["ngawi2019"], 3) == 0.884
    assert round((auc["brebes"] + (auc["ngawi"] + auc["ngawi2019"]) / 2) / 2, 3) == 0.876


@needs_examples
@pytest.mark.skipif(not torch.cuda.is_available(), reason="trains 3 CNN seeds: about 3 minutes on a GPU")
def test_demak_history_example_matches_the_reported_auc(combined, tmp_path):
    bundle, dev = combined
    s = oa.run("history", EX / "demak_features_30m.tif", EX / "demak_wave1_change_10m.tif",
               EX / "demak_16mar_change_10m.tif", combined=bundle, out_dir=tmp_path / "m", device=dev,
               log=lambda *_: None)["summary"]
    assert s["label_counts"]["train"]["flooded"] == 96_075
    assert s["label_counts"]["test"]["flooded"] == 481_147            # the website's 16 Mar labels
    assert abs(s["scores"]["ensemble"]["auc"] - 0.880) < 0.01        # Phase 7e: Ensemble 0.880 (retraining varies)


# --------------------------------------------------------------------------- API


def test_api_examples_and_errors(files, tiny_bundle, monkeypatch):
    from fastapi.testclient import TestClient

    import app.server as srv

    monkeypatch.setattr(srv, "_combined_bundle", lambda: tiny_bundle)
    monkeypatch.setattr(srv, "device", lambda: CPU)
    monkeypatch.setattr(oa, "JOBS", files["dir"] / "jobs")
    client = TestClient(srv.app)
    info = client.get("/api/own/examples").json()
    assert {x["name"] for x in info["examples"]} == set(srv.OWN_EXAMPLES)
    assert info["limits_mb"] == {"features": 200, "change": 300}
    assert client.get("/api/own/file/secret.tif").status_code == 404
    assert client.get("/api/own/file/..%2F..%2Fpyproject.toml").status_code == 404

    def run(**fs):
        up = {k: (Path(v).name, Path(v).read_bytes(), "image/tiff") for k, v in fs.items()}
        r = client.post("/api/own/run", data={"mode": "new"}, files=up)
        assert r.status_code == 200, r.text
        for _ in range(600):
            j = client.get(f"/api/own/job/{r.json()['job']}").json()
            if j["state"] in ("done", "error"):
                return j
            import time
            time.sleep(0.05)
        raise AssertionError("job did not finish")

    j = run(features=files["features"], test=files["test"])
    assert j["state"] == "done" and j["result"]["scores"]["ensemble"]["auc"] >= 0
    assert j["result"]["images"]["risk_ensemble"].startswith("data:image/png")
    shifted = _write(files["dir"] / "far.tif", _change(), from_origin(LON0 + 0.5, LAT0, DEG10, DEG10))
    j = run(features=files["features"], test=shifted)
    assert j["state"] == "error" and j["error_code"] == "bounds" and j["error_params"]["what"] == "test flood map"
    assert not list((files["dir"] / "jobs" / "jobs").glob("*/features.tif"))   # uploads are deleted afterwards
    r = client.post("/api/own/run", data={"mode": "history"},
                    files={"features": ("f.tif", Path(files["features"]).read_bytes(), "image/tiff")})
    assert r.status_code == 400 and "earlier flood map" in r.json()["detail"]
