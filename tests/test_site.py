"""Presentation website: rendering helpers, asset builder and the local API (app/)."""

import io
import json

import numpy as np
import pandas as pd
import pytest
import rasterio
from PIL import Image
from rasterio.transform import from_origin

from app import render
from app.build_assets import LIVE, REPO, build_results
from src.predict import MASK_NODATA
from src.radar_model import MAIN, MODELS, files

fastapi = pytest.importorskip("fastapi")
from fastapi.testclient import TestClient  # noqa: E402

from app.server import app  # noqa: E402

client = TestClient(app)
HAVE_MODELS = all(p.exists() for m in MODELS for p in files(m))
HAVE_TEST_CHIPS = (REPO / "data" / "work" / "splits" / "flood_test_data.csv").exists()


def test_png_round_trip_and_colours():
    m = np.array([[0, 1], [MASK_NODATA, 1]], np.uint8)
    perm = np.array([[0, 1], [0, 0]], np.uint8)
    rgb = render.water_map(m, perm)
    img = np.asarray(Image.open(io.BytesIO(render.png_bytes(rgb))))
    np.testing.assert_array_equal(img, rgb)
    assert tuple(rgb[0, 1]) == tuple(render.hex_rgb(render.PERMANENT_COLOR))
    assert tuple(rgb[1, 1]) == tuple(render.hex_rgb(render.WATER_COLOR))
    assert tuple(rgb[1, 0]) == tuple(render.hex_rgb(render.NODATA_COLOR))
    assert render.data_url(rgb).startswith("data:image/png;base64,")


def test_error_map_classes():
    pred = np.array([1, 1, 0, 0, 1])
    lab = np.array([1, 0, 1, 0, -1])
    rgb = render.error_map(pred, lab)
    from src.viz.plots import ERROR_COLORS
    for i, k in enumerate(["tp", "fp", "fn", "tn", "nodata"]):
        assert tuple(rgb[i]) == tuple(render.hex_rgb(ERROR_COLORS[k]))


def test_prob_map_ramp_and_thin():
    p = np.array([[0.0, 1.0, np.nan]])
    rgb = render.prob_map(p, invalid=np.array([[False, False, True]]))
    assert tuple(rgb[0, 0]) == tuple(render.hex_rgb(render.PROB_RAMP[0]))
    assert tuple(rgb[0, 1]) == tuple(render.hex_rgb(render.PROB_RAMP[-1]))
    assert tuple(rgb[0, 2]) == tuple(render.hex_rgb(render.NODATA_COLOR))
    assert render.thin(np.zeros((3000, 1000)), 1000).shape == (1000, 334)
    assert render.jpeg_bytes(np.zeros((8, 8, 3)))[:2] == b"\xff\xd8"


def test_build_results_means_seeds(tmp_path):
    rows = [{"exp": "e1_unet_s1", "tier": "work", "split": "test", "seed": s, "iou": v, "precision": .7, "recall": .6}
            for s, v in [(42, .5), (0, .52), (1, .54)]]
    rows += [{"exp": "e1_unet_s1", "tier": "work", "split": "valid", "seed": 42, "iou": .6, "precision": .7, "recall": .6},
             {"exp": "baseline_otsu_provided", "tier": "work", "split": "test", "seed": 0, "iou": .49,
              "precision": None, "recall": None},
             {"exp": "e2_unet_s2", "tier": "dev", "split": "test", "seed": 42, "iou": .9, "precision": 1, "recall": 1}]
    p = tmp_path / "results.csv"
    pd.DataFrame(rows).to_csv(p, index=False)
    out = build_results(p)
    assert [e["id"] for e in out["experiments"]] == ["e1_unet_s1"]   # dev-tier rows are ignored
    e = out["experiments"][0]
    assert e["test_iou"] == pytest.approx(0.52) and e["valid_iou"] == pytest.approx(0.6) and len(e["test_seeds"]) == 3
    assert out["baselines"] == [{"id": "baseline_otsu_provided", "label": "Otsu (dataset-provided)", "test_iou": 0.49}]
    assert [m["id"] for m in out["live"]] == ["unet_radar", "segformer_radar"]
    first = out["scores"]["methods"][0]           # the site's model leads the table on every dataset
    assert first["id"] == MAIN and all(first[d["id"]][0] == max(m[d["id"]][0] for m in out["scores"]["methods"])
                                       for d in out["scores"]["datasets"])
    json.dumps(out)


def test_status_and_static_index():
    s = client.get("/api/status").json()
    assert set(s["experiments"]) == {"unet_radar", "segformer_radar"} == set(LIVE) == set(MODELS)   # radar only
    r = client.get("/")
    assert r.status_code == 200 and "Seeing floods through clouds" in r.text


def test_unknown_chip_and_experiment_are_404():
    assert client.get("/api/chips/..%2F..%2Fsecret").status_code == 404
    assert client.post("/api/predict/chip", json={"chip_id": "nope", "exp": MAIN}).status_code == 404
    assert client.post("/api/warmup/not_an_exp").status_code == 404
    assert client.get("/api/samples/..%2Fserver.py").status_code == 404
    assert client.get("/api/download/deadbeef").status_code == 404


def _tif(tmp_path, bands: int, size: int = 64) -> bytes:
    p = tmp_path / "x.tif"
    with rasterio.open(p, "w", driver="GTiff", width=size, height=size, count=bands, dtype="float32",
                       crs="EPSG:4326", transform=from_origin(110.0, -6.0, 1e-4, 1e-4)) as dst:
        dst.write(np.full((bands, size, size), -12.0, np.float32))
    return p.read_bytes()


def test_upload_rejects_wrong_inputs(tmp_path):
    r = client.post("/api/predict/upload", files={"file": ("a.png", b"x", "image/png")})
    assert r.status_code == 400
    for bands in (4, 13):          # 13 = Sentinel-2: optical images are not accepted
        r = client.post("/api/predict/upload", files={"file": ("a.tif", _tif(tmp_path, bands), "image/tiff")})
        assert r.status_code == 400 and "2 radar bands" in r.json()["detail"]
    r = client.post("/api/predict/upload", files={"file": ("a.tif", _tif(tmp_path, 2), "image/tiff")},
                    data={"exp": "e2_unet_s2"})
    assert r.status_code == 404   # the optical model is no longer offered


@pytest.mark.skipif(not (HAVE_MODELS and HAVE_TEST_CHIPS), reason="needs the radar models and the work-tier test chips")
def test_live_chip_and_upload_prediction(tmp_path):
    # the site must give the per-chip scores of the final test (outputs/radar_optimal/final_test.json)
    rec = next(c for c in json.loads((REPO / "app/static/assets/chips.json").read_text(encoding="utf-8")) if c["id"] == "Nigeria_812045")
    for exp in MODELS:
        r = client.post("/api/predict/chip", json={"chip_id": rec["id"], "exp": exp})
        assert r.status_code == 200
        j = r.json()
        assert j["n_models"] == 3 and set(j["images"]) == {"prob", "overlay", "errors"}
        assert j["scores"]["iou"] == pytest.approx(rec["iou"][exp], abs=0.005)

    r = client.post("/api/predict/upload", files={"file": ("s1.tif", _tif(tmp_path, 2, 600), "image/tiff")})
    assert r.status_code == 200
    j = r.json()
    assert j["kind"] == "s1" and j["exp"] == MAIN and j["shape"] == [600, 600]
    tif = client.get(j["download"]).content
    with rasterio.MemoryFile(tif) as mf, mf.open() as src:
        assert src.shape == (600, 600) and src.crs.to_string() == "EPSG:4326"
