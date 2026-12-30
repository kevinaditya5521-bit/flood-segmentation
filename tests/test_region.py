"""'Test a new area': validation, resampling, the risk zone, saved susceptibility models, the pipeline and API."""

import io
import json
import zipfile
import shutil
from pathlib import Path

import numpy as np
import pytest
import rasterio
import torch
from rasterio.transform import from_origin

from src import region as rg
from src.gee.export_indonesia import METERS_PER_DEGREE
from src.gee.terrain import TERRAIN_BANDS
from src.predict import MASK_NODATA
from src.susceptibility import (MODEL_VERSION, derive_features, load_saved_model, predict_susceptibility,
                                prepare_features, train_saved_model)

DEG10 = 10 / METERS_PER_DEGREE
N30 = 32                       # 30 m cells per side (patches must divide by 16 for the CNN)
N10 = N30 * 3
LON0, LAT0 = 110.0, -6.0
CPU = torch.device("cpu")


def _write(path, arr, transform, names=None, nodata=None, dtype=None):
    path.parent.mkdir(parents=True, exist_ok=True)
    arr = np.asarray(arr)
    with rasterio.open(path, "w", driver="GTiff", width=arr.shape[2], height=arr.shape[1], count=arr.shape[0],
                       dtype=dtype or arr.dtype, crs="EPSG:4326", transform=transform, nodata=nodata) as dst:
        dst.write(arr.astype(dtype or arr.dtype))
        if names:
            dst.descriptions = tuple(names)
    return path


def _terrain(n=N30, seed=0):
    """A synthetic 14-band stack: low ground in the west, a river column, some built-up land."""
    rng = np.random.default_rng(seed)
    x = np.linspace(0, 1, n)[None, :].repeat(n, 0)
    b = {"elev": 2 + 80 * x + rng.normal(0, 1, (n, n)), "slope": 1 + 10 * x, "hand": 1 + 30 * x,
         "upa": np.where(np.arange(n)[None, :] == n // 3, 500.0, 1.0).repeat(n, 0), "occurrence": np.zeros((n, n))}
    b["occurrence"][:, : n // 8] = 95.0          # permanent water strip on the west edge
    wc = {c: np.zeros((n, n)) for c in TERRAIN_BANDS if c.startswith("wc_")}
    wc["wc_40"][:] = 0.7
    wc["wc_50"][:] = 0.3
    b.update(wc)
    return np.stack([b[k] for k in TERRAIN_BANDS]).astype(np.float32)


def _s1(flood: bool, n=N10):
    """VV/VH in dB: water (-25 dB) on the west side; more of it on the flood date."""
    s1 = np.full((2, n, n), -8.0, np.float32)
    wet = n // 8 + (n // 3 if flood else 0)
    s1[:, :, :wet] = -25.0
    return s1


@pytest.fixture
def region_dirs(tmp_path, monkeypatch):
    data = tmp_path / "data"
    root = data / "regions"
    cache = tmp_path / "outputs" / "regions"
    monkeypatch.setattr(rg, "REGIONS_ROOT", root)
    monkeypatch.setattr(rg, "CACHE_ROOT", cache)
    monkeypatch.setattr(rg, "DATA_ROOT", data)
    import src.susceptibility_experiments as se
    monkeypatch.setattr(se, "EXP_ROOT", tmp_path / "no_experiments")   # no combined model: the main model is used
    return data, root, cache


def make_region(root, name="testland", before=True, jrc=True, terrain_transform=None, terrain=None, names=None):
    d = root / name
    t10 = from_origin(LON0, LAT0, DEG10, DEG10)
    t30 = terrain_transform or from_origin(LON0, LAT0, 3 * DEG10, 3 * DEG10)
    files = {"s1_flood": "s1_flood.tif", "terrain": "terrain.tif"}
    _write(d / "s1_flood.tif", _s1(True), t10, ["VV", "VH"])
    _write(d / "terrain.tif", _terrain() if terrain is None else terrain, t30, names or TERRAIN_BANDS)
    if before:
        _write(d / "s1_before.tif", _s1(False), t10, ["VV", "VH"])
        files["s1_before"] = "s1_before.tif"
    if jrc:
        perm = np.zeros((1, N10, N10), np.uint8)
        perm[0, :, : N10 // 8] = 1
        _write(d / "jrc.tif", perm, t10, ["permanent_water"])
        files["jrc"] = "jrc.tif"
    (d / "region.json").write_text(json.dumps({"title": "Test land", "flood_date": "2024-01-02", "files": files}),
                                   encoding="utf-8")
    return d


def fake_water_mask(loaded, s1_path, batch_size=4, lock=None):
    """Stands in for E1: water where VH < -18 dB."""
    with rasterio.open(s1_path) as src:
        vh = src.read(2)
    return (vh < -18).astype(np.uint8)


FAKE_E1 = ([object(), object(), object()], {"name": "e1_unet_s1"}, CPU)


@pytest.fixture(scope="module")
def bundle(tmp_path_factory):
    """A tiny saved susceptibility model (1 CNN seed, a few steps), trained on the synthetic stack."""
    raw = _terrain(seed=1)
    feats, names, valid = derive_features(raw, list(TERRAIN_BANDS))
    y = (raw[TERRAIN_BANDS.index("elev")] < 30).astype(np.int8)
    case = {"features": feats, "names": names, "valid": valid, "labels": {"wave1": y}, "event": "synthetic"}
    d = tmp_path_factory.mktemp("sus_model")
    meta = train_saved_model(case, d, "terrain_only", seeds=(0,), epochs=1, steps=2, device=CPU, log=lambda *_: None)
    return d, meta


# --------------------------------------------------------------------------- saved susceptibility model


def test_saved_model_round_trip(bundle):
    d, meta = bundle
    assert meta["version"] == MODEL_VERSION and meta["variant"] == "terrain_only"
    assert "occurrence" not in meta["features"] and len(meta["features"]) == 14
    assert set(meta["clip_ranges"]) == {"elev", "slope"}
    lr = json.loads((d / "logreg.json").read_text())
    assert len(lr["weights"]) == len(meta["features"]) and isinstance(lr["bias"], float)
    b = load_saved_model(d, CPU)
    assert len(b["cnn"]) == 1
    assert torch.allclose(b["logreg"].lin.bias, torch.tensor([lr["bias"]]))
    feats, names, valid = derive_features(_terrain(seed=2), list(TERRAIN_BANDS))
    valid[0, 0] = False
    out = predict_susceptibility(b, feats, names, valid)
    for k in ("cnn", "logreg"):
        assert out[k].shape == valid.shape and np.isnan(out[k][0, 0])
        assert np.all((out[k][valid] >= 0) & (out[k][valid] <= 1))


def test_prepare_features_clips_and_needs_every_feature(bundle):
    d, meta = bundle
    feats, names, valid = derive_features(_terrain(), list(TERRAIN_BANDS))
    feats[names.index("elev")][:] = 5000.0       # far above anything in training
    _, report = prepare_features(meta, feats, names, valid)
    assert report["elev"]["outside_frac"] == 1.0
    with pytest.raises(ValueError, match="lacks"):
        prepare_features(meta, feats[1:], names[1:], valid)


def test_saved_model_version_is_checked(bundle, tmp_path):
    d, meta = bundle
    for f in d.iterdir():
        (tmp_path / f.name).write_bytes(f.read_bytes())
    (tmp_path / "model.json").write_text(json.dumps(meta | {"version": 999}))
    with pytest.raises(ValueError, match="version"):
        load_saved_model(tmp_path, CPU)
    with pytest.raises(FileNotFoundError):
        load_saved_model(tmp_path / "nope", CPU)


# --------------------------------------------------------------------------- validation and grids


def test_validate_terrain_by_name_not_order(tmp_path):
    t = from_origin(LON0, LAT0, 3 * DEG10, 3 * DEG10)
    arr = _terrain()
    order = list(reversed(TERRAIN_BANDS))
    p = _write(tmp_path / "shuffled.tif", arr[[TERRAIN_BANDS.index(n) for n in order]], t, order)
    got, names, _ = rg.validate_terrain(p)
    assert names == order
    np.testing.assert_array_equal(got[names.index("elev")], arr[0])


@pytest.mark.parametrize("case, match", [
    ("13 bands", "expected 14 bands"),
    ("no names", "no names"),
    ("wrong name", "missing"),
    ("land cover out of range", "class shares"),
    ("negative slope", "slope"),
])
def test_validate_terrain_rejects_bad_stacks(tmp_path, case, match):
    t = from_origin(LON0, LAT0, 3 * DEG10, 3 * DEG10)
    arr, names = _terrain(), list(TERRAIN_BANDS)
    if case == "13 bands":
        arr, names = arr[:13], names[:13]
    elif case == "no names":
        names = None
    elif case == "wrong name":
        names[0] = "dem"
    elif case == "land cover out of range":
        arr[TERRAIN_BANDS.index("wc_40")] = 5.0
    elif case == "negative slope":
        arr[TERRAIN_BANDS.index("slope")] = -3.0
    p = _write(tmp_path / "bad.tif", arr, t, names)
    with pytest.raises(ValueError, match=match):
        rg.validate_terrain(p)


def test_validate_s1_needs_two_bands(tmp_path):
    t = from_origin(LON0, LAT0, DEG10, DEG10)
    with pytest.raises(ValueError, match="2 bands"):
        rg.validate_s1(_write(tmp_path / "x.tif", np.zeros((3, 30, 30), np.float32), t))


def test_resample_identity_and_mismatched_grid():
    prof = {"height": N10, "width": N10, "crs": rasterio.crs.CRS.from_epsg(4326),
            "transform": from_origin(LON0, LAT0, DEG10, DEG10)}
    shape30, t30 = rg.grid30(prof)
    assert shape30 == (N30, N30) and np.isclose(t30.a, 3 * DEG10) and t30.c == LON0
    arr = _terrain()
    same = {"height": N30, "width": N30, "crs": prof["crs"], "transform": t30}
    assert rg.resample(arr, same, shape30, t30, prof["crs"], rg.Resampling.bilinear) is arr
    # a 15 m stack covering the same box -> resampled onto the 30 m grid
    fine = {"height": 2 * N30, "width": 2 * N30, "crs": prof["crs"],
            "transform": from_origin(LON0, LAT0, 1.5 * DEG10, 1.5 * DEG10)}
    big = np.repeat(np.repeat(arr, 2, axis=1), 2, axis=2)
    out = rg.resample(big, fine, shape30, t30, prof["crs"], rg.Resampling.bilinear)
    assert out.shape == (14, N30, N30)
    np.testing.assert_allclose(out[TERRAIN_BANDS.index("slope")], arr[TERRAIN_BANDS.index("slope")], atol=0.2)


def test_rank_and_top_zone_is_twenty_percent():
    rng = np.random.default_rng(0)
    score = rng.random((50, 50)).astype(np.float32)
    where = np.ones((50, 50), bool)
    where[:10] = False
    r = rg.rank_within(score, where)
    assert np.isnan(r[:10]).all() and np.nanmax(r) == 1.0
    z = rg.top_zone(r)
    assert abs(z.sum() / where.sum() - 0.2) < 0.01
    assert score[z].min() >= score[where & ~z].max()


# --------------------------------------------------------------------------- regions and the pipeline


def test_region_lookup_and_paths_stay_inside_data(region_dirs):
    data, root, _ = region_dirs
    make_region(root)
    assert list(rg.list_regions(root)) == ["testland"]
    with pytest.raises(KeyError):
        rg.get_region("../testland", root)
    bad = root / "escape"
    bad.mkdir(parents=True)
    (bad / "region.json").write_text(json.dumps({"files": {"s1_flood": "../../../secret.tif", "terrain": "t.tif"}}))
    with pytest.raises(ValueError, match="outside"):
        rg.region_files(rg.get_region("escape", root), root, data)


def test_run_region_end_to_end(region_dirs, bundle, monkeypatch):
    data, root, cache = region_dirs
    make_region(root)
    monkeypatch.setattr(rg, "water_mask", fake_water_mask)
    b = load_saved_model(bundle[0], CPU)
    s = rg.run_region("testland", FAKE_E1, b, cache / "testland", root, data, log=lambda *_: None)
    a = s["areas_km2"]
    assert s["has_before"] and not s["permanent_water_estimate"] and not s["terrain_resampled"]
    assert a["new_water_km2"] > 0 and a["new_water_hand_km2"] <= a["new_water_km2"]
    assert abs(a["new_water_km2"] - a["new_water_hand_km2"] - a["removed_by_hand_km2"]) < 1e-6
    flood = s["arrays"]["flood"]
    assert flood.shape == (N10, N10) and not flood[:, : N10 // 8].any()     # permanent / before water removed
    assert s["scores"] is not None and 0 <= s["scores"]["cnn"]["auc"] <= 1
    assert set(s["timings_s"]) >= {"validate", "resample", "water_flood", "water_before", "susceptibility", "score", "total"}
    assert abs(s["zone_km2"]["cnn"] / s["land_km2"] - 0.2) < 0.05
    written = json.loads((cache / "testland" / "summary.json").read_text())
    for f in written["files"].values():
        assert (cache / "testland" / f).exists()
    with rasterio.open(cache / "testland" / written["files"]["flood"]) as src:
        assert src.crs.to_epsg() == 4326 and src.nodata == MASK_NODATA


def test_run_region_without_before_or_jrc_and_offset_terrain(region_dirs, bundle, monkeypatch):
    data, root, cache = region_dirs
    # terrain shifted by half a 30 m cell: must be resampled, not rejected
    make_region(root, before=False, jrc=False,
                terrain_transform=from_origin(LON0 - 1.5 * DEG10, LAT0 + 1.5 * DEG10, 3 * DEG10, 3 * DEG10))
    monkeypatch.setattr(rg, "water_mask", fake_water_mask)
    s = rg.run_region("testland", FAKE_E1, load_saved_model(bundle[0], CPU), None, root, data, log=lambda *_: None)
    assert s["terrain_resampled"] and s["permanent_water_estimate"] and not s["has_before"]
    assert any("estimate" in w for w in s["warnings"]) and any("pre-flood" in w for w in s["warnings"])
    assert "water_before" not in s["timings_s"]


def test_hand_filter_drops_high_water(region_dirs, bundle, monkeypatch):
    data, root, cache = region_dirs
    terrain = _terrain()
    terrain[TERRAIN_BANDS.index("hand")] = 50.0                    # everything far above the river
    make_region(root, terrain=terrain)
    monkeypatch.setattr(rg, "water_mask", fake_water_mask)
    s = rg.run_region("testland", FAKE_E1, load_saved_model(bundle[0], CPU), None, root, data, log=lambda *_: None)
    assert s["areas_km2"]["new_water_km2"] > 0 and s["areas_km2"]["new_water_hand_km2"] == 0
    assert s["scores"] is None


# --------------------------------------------------------------------------- API


fastapi = pytest.importorskip("fastapi")


def test_region_api_run_cache_download(region_dirs, bundle, monkeypatch):
    from fastapi.testclient import TestClient

    import app.server as srv

    data, root, cache = region_dirs
    make_region(root)
    monkeypatch.setattr(rg, "water_mask", fake_water_mask)
    monkeypatch.setattr(srv, "get_models", lambda exp: FAKE_E1)
    b = load_saved_model(bundle[0], CPU)
    monkeypatch.setattr(srv, "susceptibility_bundle", lambda: b)
    client = TestClient(srv.app)

    lst = client.get("/api/regions").json()
    assert [r["name"] for r in lst] == ["testland"] and lst[0]["cached"] is False
    assert client.post("/api/region/run", json={"name": "nowhere"}).status_code == 404
    assert client.post("/api/region/run", json={"name": "../regions/testland"}).status_code == 404

    r = client.post("/api/region/run", json={"name": "testland"})
    assert r.status_code == 200, r.text
    j = r.json()
    assert j["cached"] is False and set(j["images"]) == {"flood", "radar", "risk_cnn", "risk_logreg", "risk_ensemble"}
    assert set(j["scores"]) == {"cnn", "logreg", "ensemble"} and j["susceptibility_model"]["ensemble_cnn_weight"] == 0.5
    assert j["images"]["risk_cnn"].startswith("data:image/png;base64,")
    assert {"load_water", "render", "total"} <= set(j["timings_s"])
    assert "arrays" not in j

    r2 = client.post("/api/region/run", json={"name": "testland"}).json()
    assert r2["cached"] is True and r2["areas_km2"] == j["areas_km2"]
    assert client.get("/api/regions").json()[0]["cached"] is True

    z = client.get(j["download"])
    assert z.status_code == 200
    names = zipfile.ZipFile(io.BytesIO(z.content)).namelist()
    assert "summary.json" in names and any(n.endswith("_new_flood_water.tif") for n in names)
    assert client.get("/api/region/nowhere/download").status_code == 404


def test_region_api_refresh_recomputes_and_plain_run_uses_cache(region_dirs, bundle, monkeypatch):
    """'Run again (no cache)' sends refresh=true: the whole pipeline runs again; a plain run reads the cache."""
    from fastapi.testclient import TestClient

    import app.server as srv

    data, root, cache = region_dirs
    make_region(root)
    monkeypatch.setattr(rg, "water_mask", fake_water_mask)
    monkeypatch.setattr(srv, "get_models", lambda exp: FAKE_E1)
    b = load_saved_model(bundle[0], CPU)
    monkeypatch.setattr(srv, "susceptibility_bundle", lambda: b)
    calls = []
    real_run = rg.run_region
    monkeypatch.setattr(rg, "run_region", lambda *a, **k: calls.append(1) or real_run(*a, **k))
    client = TestClient(srv.app)

    first = client.post("/api/region/run", json={"name": "testland"}).json()
    cached = client.post("/api/region/run", json={"name": "testland"}).json()
    assert len(calls) == 1 and first["cached"] is False and cached["cached"] is True and "cache_ms" in cached
    again = client.post("/api/region/run", json={"name": "testland", "refresh": True}).json()
    assert len(calls) == 2 and again["cached"] is False
    assert {"validate", "water_flood", "susceptibility", "render", "total"} <= set(again["timings_s"])
    assert again["areas_km2"] == first["areas_km2"]
    # the refreshed result replaces the cache, so the next plain run is instant again
    assert client.post("/api/region/run", json={"name": "testland"}).json()["cached"] is True and len(calls) == 2


def test_site_has_the_no_cache_button():
    from app.build_assets import REPO

    html = (REPO / "app" / "static" / "index.html").read_text(encoding="utf-8")
    js = (REPO / "app" / "static" / "app.js").read_text(encoding="utf-8")
    assert 'id="rg-refresh"' in html and "Run again (no cache)" in html
    assert 'runRegion(true)' in js and "refresh" in js


def test_open_water_beyond_jrc_is_not_ranked(region_dirs, bundle, monkeypatch):
    """Sea that JRC misses (WorldCover says water) must not be ranked or fall in the top-20% zone."""
    data, root, cache = region_dirs
    terrain = _terrain()
    sea = np.s_[:, -4:]                                            # east strip: open sea, no JRC water
    for c in TERRAIN_BANDS:
        if c.startswith("wc_"):
            terrain[TERRAIN_BANDS.index(c)][sea] = 0.0
    terrain[TERRAIN_BANDS.index("wc_80")][sea] = 1.0
    terrain[TERRAIN_BANDS.index("elev")][sea] = 0.0
    terrain[TERRAIN_BANDS.index("slope")][sea] = 0.0
    terrain[TERRAIN_BANDS.index("hand")][sea] = np.nan
    make_region(root, terrain=terrain)
    monkeypatch.setattr(rg, "water_mask", fake_water_mask)
    s = rg.run_region("testland", FAKE_E1, load_saved_model(bundle[0], CPU), None, root, data, log=lambda *_: None)
    for k in ("cnn", "logreg"):
        assert np.isnan(s["arrays"][f"rank_{k}"][sea]).all()
        assert not s["arrays"][f"zone_{k}"][sea].any()
    assert s["open_water_not_ranked_km2"] > 0


# --------------------------------------------------------------------------- susceptibility experiments


def test_experiment_case_matches_the_region_pipeline(region_dirs, bundle, monkeypatch):
    from src import susceptibility_experiments as sx

    data, root, cache = region_dirs
    make_region(root)
    monkeypatch.setattr(rg, "water_mask", fake_water_mask)
    b = load_saved_model(bundle[0], CPU)
    s = rg.run_region("testland", FAKE_E1, b, None, root, data, log=lambda *_: None)
    case = sx.region_case("testland", FAKE_E1, root, data)
    np.testing.assert_array_equal(case["flood10"], s["arrays"]["flood"])
    y = case["labels"]["flood"]
    assert s["label_counts"] == {"flooded": int((y == 1).sum()), "dry": int((y == 0).sum())}
    sc = sx.score_bundle(b, case)
    assert abs(sc["cnn"]["auc"] - s["scores"]["cnn"]["auc"]) < 1e-6
    assert abs(sc["logreg"]["auc"] - s["scores"]["logreg"]["auc"]) < 1e-6
    lo, hi = sc["cnn"]["auc_seeds"]
    assert lo <= hi
    # leaving cells out of the scoring
    crop = np.zeros_like(case["valid"])
    crop[:, : N30 // 2] = True
    assert sx.score_bundle(b, case, exclude=crop)["cnn"]["n_cells"] < sc["cnn"]["n_cells"]
    lc = sx.landcover_shares(case)
    assert abs(sum(v["flood"] for v in lc.values()) - 1) < 1e-3 and abs(sum(v["land"] for v in lc.values()) - 1) < 1e-3
    share = sx.wet_share(case["flood10"], np.ones(case["valid"].shape, np.float32), case["land"])
    assert 0 < share < 1 and sx.wet_share(None, crop, crop) is None


def test_combine_cases_side_by_side_with_a_gap():
    from src import susceptibility_experiments as sx

    def case(h, w, v):
        return {"event": f"e{v}", "names": ["a", "b"], "features": np.full((2, h, w), v, np.float32),
                "valid": np.ones((h, w), bool), "labels": {"flood": np.full((h, w), 1, np.int8)}}

    c = sx.combine_cases([case(10, 6, 1), case(8, 5, 2)], gap=4)
    assert c["features"].shape == (2, 10, 6 + 4 + 5) and c["event"] == "e1+e2"
    assert not c["valid"][:, 6:10].any() and (c["labels"]["flood"][:, 6:10] == -1).all()
    assert not c["valid"][8:, 10:].any() and (c["labels"]["flood"][8:, 10:] == -1).all()   # padded rows
    assert (c["features"][:, :8, 10:] == 2).all()
    with pytest.raises(ValueError):
        sx.combine_cases([case(4, 4, 1), {**case(4, 4, 2), "names": ["a", "c"]}])


def test_evaluate_region_scores_each_model_with_and_without_cropland(region_dirs, bundle, monkeypatch):
    from src import susceptibility_experiments as sx

    data, root, cache = region_dirs
    make_region(root)
    monkeypatch.setattr(rg, "water_mask", fake_water_mask)
    b = load_saved_model(bundle[0], CPU)
    case = sx.region_case("testland", FAKE_E1, root, data)
    res = sx.evaluate_region(case, {"main": ("A", b), "other": ("A + B", b)}, crop_share=0.5)
    assert res["region"] == "testland" and len(res["rows"]) == 6            # 2 models x (CNN, LR, ensemble)
    assert {r["kind"] for r in res["rows"]} == {"cnn", "logreg", "ensemble"}
    cnn = [r for r in res["rows"] if r["kind"] == "cnn"]
    assert all("auc_seeds" in r and r["flooded_cells"] > 0 for r in cnn)
    assert cnn[0]["auc"] == cnn[1]["auc"]                      # same bundle -> same score
    # the synthetic stack is 70% cropland everywhere, so nothing is left once cropland is excluded
    assert res["rice"]["scores_without_cropland"]["main/cnn"]["n_cells"] == 0
    assert abs(res["rice"]["landcover"]["cropland"]["flood"] - 0.7) < 1e-3


def test_mask_cropland_removes_training_labels_only_on_cropland():
    from src import susceptibility_experiments as sx

    names = ["elev", "wc_40"]
    feats = np.zeros((2, 4, 4), np.float32)
    feats[1, :, :2] = 0.8                                  # west half is cropland
    y = np.ones((4, 4), np.int8)
    case = {"event": "x", "features": feats, "names": names, "valid": np.ones((4, 4), bool), "labels": {"flood": y}}
    m = sx.mask_cropland(case, 0.5)
    assert (m["labels"]["flood"][:, :2] == -1).all() and (m["labels"]["flood"][:, 2:] == 1).all()
    assert (case["labels"]["flood"] == 1).all()            # the original is untouched
    assert m["features"] is feats and "no cropland" in m["event"]


def test_model_dir_keeps_experiments_apart_from_the_main_model():
    from src import susceptibility_experiments as sx
    from src.susceptibility import MODEL_DIR

    assert sx.model_dir("main") == MODEL_DIR
    assert sx.model_dir("train_cirebon") == sx.EXP_ROOT / "train_cirebon"
    for bad in ("../susceptibility_model", "a/b", ".hidden"):
        with pytest.raises(ValueError):
            sx.model_dir(bad)


def test_validate_terrain_fills_open_sea_beyond_worldcover(tmp_path):
    """Sea at 0 m with no WorldCover data becomes open water; missing land cover on land is still rejected."""
    t = from_origin(LON0, LAT0, 3 * DEG10, 3 * DEG10)
    arr = _terrain()
    wc = [TERRAIN_BANDS.index(c) for c in TERRAIN_BANDS if c.startswith("wc_")]
    arr[TERRAIN_BANDS.index("elev")][:4, :] = 0.0
    arr[np.ix_(wc, range(4), range(N30))] = np.nan
    got, names, prof = rg.validate_terrain(_write(tmp_path / "sea.tif", arr, t, TERRAIN_BANDS))
    assert prof["open_sea_filled_cells"] == 4 * N30
    assert (got[names.index("wc_80")][:4] == 1).all() and (got[names.index("wc_40")][:4] == 0).all()
    arr[TERRAIN_BANDS.index("elev")][:4, :] = 12.0                 # same gap, but on land
    with pytest.raises(ValueError, match="NoData where the DEM is defined"):
        rg.validate_terrain(_write(tmp_path / "land.tif", arr, t, TERRAIN_BANDS))


def test_split_new_repeat_and_memorizer_scores():
    from src import susceptibility_experiments as sx

    y1 = np.array([[1, 1, 0, 0, 0, -1]], np.int8)
    y2 = np.array([[1, 0, 1, 0, 0, 1]], np.int8)   # cell 0 repeat, cell 2 + 5 new, cells 1/3/4 dry
    s = sx.split_new_repeat(y2, y1)
    assert s["repeat"].tolist() == [[1, 0, -1, 0, 0, -1]]
    assert s["new"].tolist() == [[-1, 0, 1, 0, 0, 1]]
    where = np.ones_like(y1, bool)
    memo = (y1 == 1).astype(np.float32)
    rep = sx.scores_with_ties(memo, s["repeat"], where, frac=0.5)
    assert rep["auc"] > 0.5 and rep["capture20"] == 1.0          # top half (2 of 4 cells) holds the one repeat cell
    new = sx.scores_with_ties(memo, s["new"], where)
    assert new["auc"] < 0.5                                       # new flooding is exactly what wave 1 lacks
    # ties: with a constant score the expected capture equals the fraction of cells taken
    flat = sx.scores_with_ties(np.zeros((1, 10), np.float32), np.array([[1] * 5 + [0] * 5], np.int8),
                               np.ones((1, 10), bool), frac=0.2)
    assert abs(flat["capture20"] - 0.2) < 1e-9 and abs(flat["auc"] - 0.5) < 1e-9 and abs(flat["ap"] - 0.5) < 1e-9


def test_labels_from_masks_follow_the_region_rule():
    from src import susceptibility_experiments as sx

    n = 6
    before = np.zeros((n, n), np.uint8)
    before[:, :3] = 1                                  # west already wet
    flood = np.ones((n, n), np.uint8)
    flood[0, 0] = MASK_NODATA
    perm = np.zeros((n, n), np.uint8)
    hand10 = np.zeros((n, n), np.float32)
    hand10[3:, 3:] = 50.0                              # one 30 m cell high above the river
    y, f10 = sx.labels_from_masks(flood, before, perm, hand10, np.ones((2, 2), bool))
    assert f10[0, 0] == MASK_NODATA and not f10[:, :3][f10[:, :3] != MASK_NODATA].any()
    assert y.tolist() == [[-1, 1], [-1, 0]]            # west = already water, south-east = HAND-filtered


def test_zone_stats_model_and_memorizer():
    from src import susceptibility_experiments as sx

    # 10 cells: wave 1 flooded cell 0; wave 2 flooded cells 0, 1, 2
    y1 = np.array([[1, 0, 0, 0, 0, 0, 0, 0, 0, 0]], np.int8)
    y2 = np.array([[1, 1, 1, 0, 0, 0, 0, 0, 0, 0]], np.int8)
    u = np.ones_like(y1, bool)
    score = np.array([[0.9, 0.8, 0.7, 0.6, 0.1, 0.1, 0.1, 0.1, 0.1, 0.1]], np.float32)
    z = sx.zone_stats(score, y1, y2, u, 0.3)                   # zone = cells 0, 1, 2
    assert z["zone"].sum() == 3 and abs(z["dry_share"] - 2 / 3) < 1e-9 and z["hit_rate"] == 1.0
    assert abs(z["base_rate"] - 2 / 9) < 1e-9                 # 2 of the 9 wave-1-dry cells flood in wave 2
    m = sx.zone_stats((y1 == 1).astype(np.float32), y1, y2, u, 0.3, ties=True)
    # the memorizer's zone: cell 0 + 2 random others, which hit at the chance rate
    assert abs(m["dry_share"] - 2 / 3) < 1e-9 and abs(m["hit_rate"] - m["base_rate"]) < 1e-9


def test_first_second_case_and_a_generic_web_panel(region_dirs, bundle, monkeypatch, tmp_path):
    from src import susceptibility_experiments as sx

    data, root, cache = region_dirs
    make_region(root, name="area_jan")
    make_region(root, name="area_dec")
    monkeypatch.setattr(rg, "water_mask", fake_water_mask)
    case = sx.first_second_case("area_jan", "area_dec", FAKE_E1)
    assert set(case["labels"]) == {"first", "second"} and case["event"] == "area_jan->area_dec"
    b = load_saved_model(bundle[0], CPU)
    res = sx.new_vs_repeat(b, case, "first", ("second",))
    row = res["second"]["subsets"]["all"]
    assert {"capture10", "capture10_seeds"} <= set(row["cnn"]) and "capture10" in row["memorizer"]
    assets = tmp_path / "assets"
    out = sx.web_panel(b, case, assets, "first", "second", panel=sx.CIREBON_PANEL)
    assert out["tab"] == "Cirebon 2025" and out["first"] == "January" and set(out["cards"]) == {"top20", "top10"}
    for f in out["images"].values():
        assert (assets / f.removeprefix("assets/")).exists()
    idx = json.loads((assets / "new_vs_repeat_panels.json").read_text())
    assert [i["json"] for i in idx] == ["cirebon_new_vs_repeat.json"]
    sx.web_panel(b, case, assets, "first", "second")                     # Demak defaults: listed first
    assert [i["key"] for i in json.loads((assets / "new_vs_repeat_panels.json").read_text())] == ["demak_2024", "cirebon_2025_12"]
    # two floods on different grids are refused
    make_region(root, name="area_off", terrain_transform=from_origin(LON0 + 1, LAT0, 3 * DEG10, 3 * DEG10))
    d = root / "area_off"
    with rasterio.open(d / "s1_flood.tif") as src:
        arr, prof = src.read(), src.profile
    prof.update(transform=from_origin(LON0 + 1, LAT0, DEG10, DEG10))
    for f in ("s1_flood.tif", "s1_before.tif"):
        with rasterio.open(d / f, "w", **prof) as dst:
            dst.write(arr)
    perm = np.zeros((1, N10, N10), np.uint8)
    _write(d / "jrc.tif", perm, from_origin(LON0 + 1, LAT0, DEG10, DEG10), ["permanent_water"])
    with pytest.raises(ValueError, match="same grid"):
        sx.first_second_case("area_jan", "area_off", FAKE_E1)


def test_panel_json_has_no_nan():
    from src import susceptibility_experiments as sx

    out = sx._no_nan({"a": float("nan"), "b": [1.0, np.float32("nan")], "c": {"d": 2}})
    assert out == {"a": None, "b": [1.0, None], "c": {"d": 2}}
    json.loads(json.dumps(out))


# --------------------------------------------------------------------------- rank ensemble


def test_rank_ensemble_is_a_rank_average():
    from src.susceptibility import ENSEMBLE_CNN_WEIGHT, percentile_rank, rank_ensemble

    rng = np.random.default_rng(0)
    cnn, lr = rng.random((20, 20)).astype(np.float32), rng.random((20, 20)).astype(np.float32)
    where = np.ones((20, 20), bool)
    where[0] = False
    e = rank_ensemble(cnn, lr, where)
    assert np.isnan(e[0]).all() and np.isfinite(e[1:]).all()
    np.testing.assert_allclose(e, ENSEMBLE_CNN_WEIGHT * percentile_rank(cnn, where)
                               + (1 - ENSEMBLE_CNN_WEIGHT) * percentile_rank(lr, where), equal_nan=True)
    # only ranks matter: rescaling one model (a monotone change) leaves the ensemble unchanged
    np.testing.assert_allclose(rank_ensemble(cnn, np.exp(5 * lr) * 100, where), e, equal_nan=True)
    np.testing.assert_allclose(rank_ensemble(cnn, lr, where, 1.0), percentile_rank(cnn, where), equal_nan=True)
    np.testing.assert_allclose(rank_ensemble(cnn, lr, where, 0.0), percentile_rank(lr, where), equal_nan=True)
    with pytest.raises(ValueError):
        rank_ensemble(cnn, lr, where, 1.5)


def test_pipeline_reports_three_potential_maps(region_dirs, bundle, monkeypatch):
    data, root, cache = region_dirs
    make_region(root)
    monkeypatch.setattr(rg, "water_mask", fake_water_mask)
    b = load_saved_model(bundle[0], CPU)
    s = rg.run_region("testland", FAKE_E1, b, None, root, data, log=lambda *_: None)
    assert set(s["scores"]) == set(rg.SUS_MODELS) == {"cnn", "logreg", "ensemble"}
    assert set(s["zone_km2"]) == set(rg.SUS_MODELS)
    for k in rg.SUS_MODELS:
        assert f"rank_{k}" in s["arrays"] and f"zone_{k}" in s["arrays"] and f"risk_rank_{k}" in s["files"]
    # the CNN and LR scores are what they were before the ensemble was added
    feats, names, valid = derive_features(rg.validate_terrain(root / "testland" / "terrain.tif")[0], list(TERRAIN_BANDS))
    sus = predict_susceptibility(b, feats, names, valid)
    assert set(sus) == {"cnn", "logreg", "ensemble", "clip"}


def test_main_map_is_named_in_one_place(region_dirs, bundle, monkeypatch, tmp_path):
    from src import susceptibility as su
    from src import susceptibility_experiments as sx

    assert su.MAIN_MAP in ("ensemble", "cnn", "logreg") and su.ENSEMBLE_CNN_WEIGHT == 0.5
    data, root, cache = region_dirs
    make_region(root, name="area_jan")
    make_region(root, name="area_dec")
    monkeypatch.setattr(rg, "water_mask", fake_water_mask)
    b = load_saved_model(bundle[0], CPU)
    s = rg.run_region("area_dec", FAKE_E1, b, None, root, data, log=lambda *_: None)
    assert s["main_map"] == su.MAIN_MAP and s["susceptibility_model"]["ensemble_cnn_weight"] == su.ENSEMBLE_CNN_WEIGHT
    out = sx.web_panel(b, sx.first_second_case("area_jan", "area_dec", FAKE_E1), tmp_path, "first", "second",
                       panel=sx.CIREBON_PANEL)
    assert out["main"] == su.MAIN_MAP and out["images"]["risk"].endswith(f"nvr_risk_{su.MAIN_MAP}.png")
    assert {"cnn", "ensemble", "memorizer"} <= set(out["cards"]["top20"])


# --------------------------------------------------------------------------- Case studies tab for prepared regions


def test_change_from_masks_follows_the_region_rule():
    from app.build_region_case import change_from_masks

    before = np.array([[1, 0, 0, 0, 1, MASK_NODATA]], np.uint8)
    water = np.array([[1, 1, 1, 0, 0, 1]], np.uint8)
    perm = np.array([[0, 0, 0, 0, 0, 0]], np.uint8)
    hand = np.array([[0, 0, 30, 0, 0, 0]], np.float32)
    c = change_from_masks(before, water, perm, hand)
    # already water | new | new but high above the river -> dry | dry | receded | no data
    assert c.tolist() == [[1, 2, 0, 0, 3, MASK_NODATA]]


def test_build_region_case_writes_one_event(region_dirs, bundle, monkeypatch, tmp_path):
    from app import build_region_case as brc

    data, root, cache = region_dirs
    d = make_region(root, name="area")
    monkeypatch.setattr(rg, "water_mask", fake_water_mask)
    assets = tmp_path / "assets"
    assets.mkdir()
    (assets / "events.json").write_text(json.dumps([{"event": "demak_2024", "short": "Demak 2024", "title": "x"}]))
    spec = {**brc.CIREBON_CASE, "event": "area_case", "short": "Area",
            "phases": {"before_jan": (d / "s1_before.tif", "2024-12-25", "before"), "jan": (d / "s1_flood.tif", "2025-01-18", "flood")},
            "changes": {"january": ("before_jan", "jan")}, "permanent": d / "jrc.tif", "terrain": d / "terrain.tif",
            "map_presets": [["January: before vs during", "water_before_jan", "water_jan"]]}
    out = brc.build_region_case(spec, FAKE_E1, assets, log=lambda *_: None)
    assert {l["id"] for l in out["layers"]} == {"water_before_jan", "sar_before_jan", "water_jan", "sar_jan"}
    for l in out["layers"] + out["changes"]:
        assert (assets / l["file"].removeprefix("assets/")).exists()
    # the change map's new flood water equals the region pipeline's (Test a new area) number
    s = rg.run_region("area", FAKE_E1, load_saved_model(bundle[0], CPU), None, root, data, log=lambda *_: None)
    jan = out["changes"][0]["areas_km2"]["new flood water"]
    assert abs(jan - s["areas_km2"]["new_water_hand_km2"]) < 1e-9
    row = next(r for r in out["water_table"] if r["phase"] == "jan")
    assert jan > 0 and abs(row["new_vs_before_km2"] - jan) < 1e-9
    ev = json.loads((assets / "events.json").read_text())
    assert [e["event"] for e in ev] == ["demak_2024", "area_case"]
    brc.build_region_case(spec, FAKE_E1, assets, log=lambda *_: None)            # rebuilding adds no duplicate
    assert len(json.loads((assets / "events.json").read_text())) == 2
    assert out["hide_timeline"] and out["show_year"] and out["notes_box"]


def test_more_data_summary_reads_the_saved_results(tmp_path):
    from app import build_summary as bs

    regions, exp = tmp_path / "regions", tmp_path / "exp"
    for name, _ in bs.SIX:
        (regions / name).mkdir(parents=True)
        (regions / name / "web.json").write_text(json.dumps({"scores": {k: {"auc": 0.8} for k in ("cnn", "logreg", "ensemble")}}))
    exp.mkdir()
    def rows(models):
        return {"rows": [{"model": m, "kind": k, "auc": a + (0.01 if k == "logreg" else 0)} for m, a in models for k in ("cnn", "logreg")]}
    files = {"results_cirebon_A1": [("main", 0.80), ("train_demak_w1+karawang", 0.84)],
             "results_karawang_AC": [("main", 0.82), ("train_demak_w1+cirebon", 0.79), ("train_demak_w1+cirebon_nocrop", 0.85)],
             "results_pekalongan_B": [("main", 0.87), ("train_demak_w1+cirebon", 0.89), ("train_demak_w1+karawang", 0.89),
                                      ("train_demak_w1+cirebon+karawang", 0.91)],
             "results_demak_2024_D3": [("main", 0.81), ("train_demak_w1+cirebon+karawang", 0.79)]}
    for f, models in files.items():
        (exp / f"{f}.json").write_text(json.dumps(rows(models)))
    (exp / "results_cirebon_to_cirebon_2025_12.json").write_text(json.dumps(
        {m: {"subsets": {"new": {"cnn": {"auc": a}}}} for m, a in (("main", 0.744), ("train_cirebon", 0.835))}))
    out = bs.build_summary(regions, exp)
    assert len(out["six"]) == 6 and out["place_tests"] == 4 and out["improved_place_tests"] == 3
    assert out["local_history"] == {"cnn_main_new": 0.744, "cnn_local_new": 0.835}
    assert out["rice_labels"]["cnn_with_rice"] == 0.79 and out["rice_labels"]["cnn_without_rice"] == 0.85


# --------------------------------------------------------------------------- history rule (a region's own model)


def _add_history(root, name, folder="hist_model", label="Testland history (Jan)", compare_label="General model (X)"):
    p = root / name / "region.json"
    meta = json.loads(p.read_text())
    meta["history_model"] = {"folder": folder, "label": label, "compare_label": compare_label}
    p.write_text(json.dumps(meta))


def test_history_model_resolves_and_validates(region_dirs, monkeypatch, tmp_path):
    import src.susceptibility_experiments as se

    data, root, cache = region_dirs
    make_region(root)
    monkeypatch.setattr(se, "EXP_ROOT", tmp_path / "exp")
    assert rg.history_model(rg.get_region("testland", root)) is None   # no rule and no combined model on disk
    _add_history(root, "testland")
    h = rg.history_model(rg.get_region("testland", root))
    assert h["dir"] == tmp_path / "exp" / "hist_model" and h["label"] == "Testland history (Jan)"
    assert h["compare_label"] == "General model (X)"
    for bad in ("../escape", "main", ".hidden"):
        _add_history(root, "testland", folder=bad)
        with pytest.raises(ValueError):
            rg.history_model(rg.get_region("testland", root))


def test_run_region_with_history_model_scores_the_general_model_beside_it(region_dirs, bundle, monkeypatch):
    data, root, cache = region_dirs
    make_region(root)
    monkeypatch.setattr(rg, "water_mask", fake_water_mask)
    b = load_saved_model(bundle[0], CPU)
    plain = rg.run_region("testland", FAKE_E1, b, None, root, data, log=lambda *_: None)
    s = rg.run_region("testland", FAKE_E1, b, None, root, data, log=lambda *_: None, compare=(b, "General model (X)"),
                      model_label="Testland history (Jan)")
    assert plain["compare"] is None and plain["susceptibility_model"]["history"] is False
    assert s["susceptibility_model"]["label"] == "Testland history (Jan)" and s["susceptibility_model"]["history"]
    assert s["compare"]["label"] == "General model (X)" and set(s["compare"]["scores"]) == {"cnn", "logreg", "ensemble"}
    # the same model on both sides gives the same scores, and the main scores don't change with a comparison
    for k in ("cnn", "logreg", "ensemble"):
        assert s["compare"]["scores"][k]["auc"] == s["scores"][k]["auc"] == plain["scores"][k]["auc"]


def test_region_api_uses_the_history_model(region_dirs, bundle, monkeypatch, tmp_path):
    from fastapi.testclient import TestClient

    import app.server as srv
    import src.susceptibility_experiments as se

    data, root, cache = region_dirs
    make_region(root)
    exp = tmp_path / "exp"
    shutil.copytree(bundle[0], exp / "hist_model")
    monkeypatch.setattr(se, "EXP_ROOT", exp)
    _add_history(root, "testland")
    monkeypatch.setattr(rg, "water_mask", fake_water_mask)
    monkeypatch.setattr(srv, "get_models", lambda exp_name: FAKE_E1)
    main_b = load_saved_model(bundle[0], CPU)
    asked = []

    def fake_bundle(model_dir=None):
        asked.append(model_dir)
        return main_b if model_dir is None else load_saved_model(Path(model_dir), CPU)

    monkeypatch.setattr(srv, "susceptibility_bundle", fake_bundle)
    client = TestClient(srv.app)
    assert client.get("/api/regions").json()[0]["history_model"]["label"] == "Testland history (Jan)"
    j = client.post("/api/region/run", json={"name": "testland"}).json()
    assert asked == [str(exp / "hist_model"), None]          # the history model is the main one, then the general
    assert j["susceptibility_model"]["label"] == "Testland history (Jan)"
    assert j["compare"]["label"] == "General model (X)" and j["region_meta"]["history_model"]["folder"] == "hist_model"
    # changing the history model invalidates the cache
    key = srv._region_cache_key("testland")
    mj = exp / "hist_model" / "model.json"
    mj.write_text(mj.read_text().replace('"created"', '"note": "retrained", "created"'))
    assert srv._region_cache_key("testland") != key


def test_subsets_table_shape():
    import src.susceptibility_experiments as se

    m = {"auc": 0.8, "capture20": 0.5, "capture10": 0.3, "ap": 0.2, "base_rate": 0.1}
    sub = {s: {"flooded_cells": 10, "flooded_km2": 0.009, "dry_cells": 90,
               **{k: dict(m) for k in ("cnn", "logreg", "ensemble", "memorizer")}} for s in ("all", "repeat", "new")}
    t = se.subsets_table(sub)
    assert set(t) == {"all", "repeat", "new"}
    assert t["new"]["memorizer"] == {"auc": 0.8, "capture20": 0.5, "capture10": 0.3, "ap": 0.2}
    assert t["all"]["flooded_cells"] == 10 and "dry_cells" not in t["all"]


def test_cirebon_december_uses_its_own_history_model():
    """The prepared Cirebon Dec 2025 region is predicted by the Cirebon January model, with the Demak one beside it."""
    meta = rg.get_region("cirebon_2025_12", rg.REGIONS_ROOT)
    h = rg.history_model(meta)
    assert h["folder"] == "train_cirebon" and h["label"] == "Cirebon history model (Jan 2025)"
    assert h["compare_label"] == "Demak w1 model (comparison)"
    for name in ("demak_2024", "demak_2024_16mar"):   # Demak keeps the Demak wave 1 model (its own history)
        meta = rg.get_region(name, rg.REGIONS_ROOT)
        assert rg.history_model(meta) is None and meta["main_label"] == "Demak history model (wave 1)"


# the model rule per region (team decision): history model > LORO model > combined 8-area model
MODEL_RULES = {
    "cirebon_2025_12": "train_cirebon", "subang_2026_01": "train_subang_first", "pati_2026_01": "train_pati_first",
    "grobogan_2026_02": "train_grobogan_first",
    "cirebon": "loro_cirebon", "karawang": "loro_karawang", "pekalongan": "loro_pekalongan", "serang_2026_01": "loro_serang",
    "subang_2021_02": "loro_subang", "pati_2023_03": "loro_pati", "grobogan_2025_03": "loro_grobogan",
}


def test_each_region_uses_the_model_its_rule_names():
    for name, folder in MODEL_RULES.items():
        h = rg.history_model(rg.get_region(name, rg.REGIONS_ROOT))
        assert h is not None and h["folder"] == folder, name
        assert h["compare_label"] == "Demak w1 model (comparison)", name


def test_areas_without_a_rule_use_the_combined_model(region_dirs, monkeypatch, tmp_path):
    import src.susceptibility_experiments as se

    data, root, cache = region_dirs
    make_region(root)
    (tmp_path / "exp" / "train_all_regions").mkdir(parents=True)
    (tmp_path / "exp" / "train_all_regions" / "model.json").write_text("{}")
    monkeypatch.setattr(se, "EXP_ROOT", tmp_path / "exp")
    h = rg.history_model(rg.get_region("testland", root))   # e.g. an area a user adds
    assert h["folder"] == "train_all_regions" and h["label"] == "Combined model, 8 areas" and h["default"]


def test_new_and_final_test_areas_use_the_combined_model():
    for name in ("indramayu", "brebes_2024_02", "ngawi_madiun_2019_03", "ngawi_madiun_2025_03"):
        assert rg.history_model(rg.get_region(name, rg.REGIONS_ROOT))["folder"] == "train_all_regions", name


def test_final_test_areas_are_listed_and_marked():
    for name in ("brebes_2024_02", "ngawi_madiun_2019_03", "ngawi_madiun_2025_03"):
        meta = rg.get_region(name, rg.REGIONS_ROOT)
        assert not meta.get("hidden") and meta["final_test"] and meta["title"].startswith("Final test · ")
    for name in ("kendal_2025_01", "kendal_2026_02"):   # dropped by the screening rules: stay hidden
        assert rg.get_region(name, rg.REGIONS_ROOT).get("hidden")


def test_hidden_regions_are_not_listed(region_dirs, monkeypatch):
    from fastapi.testclient import TestClient

    import app.server as srv

    data, root, cache = region_dirs
    make_region(root)
    make_region(root, name="holdout")
    p = root / "holdout" / "region.json"
    meta = json.loads(p.read_text(encoding="utf-8"))
    p.write_text(json.dumps(meta | {"hidden": True}), encoding="utf-8")
    names = [r["name"] for r in TestClient(srv.app).get("/api/regions").json()]
    assert names == ["testland"]
