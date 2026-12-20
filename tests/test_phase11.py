"""Phase 11 helpers: UTM chip grid, the S2-only label rule and the scoring of eval_indo_labels."""

import sys
from pathlib import Path

import numpy as np
import rasterio

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts"))
import eval_indo_labels as ev  # noqa: E402
import indo_labels as L  # noqa: E402


def test_grid_cells_are_5120_m_and_inside_the_box():
    from rasterio.warp import transform
    for a in L.AREAS.values():
        cells = L.grid_cells(a)
        assert len(cells) >= 60
        for _, _, x0, y1 in cells:
            assert x0 % L.CELL == 0 and y1 % L.CELL == 0
        xs, ys = transform(f"EPSG:{a['epsg']}", "EPSG:4326", [c[2] for c in cells] + [c[2] + L.CELL for c in cells],
                           [c[3] for c in cells] + [c[3] - L.CELL for c in cells])
        lo, la, hi, ha = a["bbox"]
        assert min(xs) >= lo - 1e-6 and max(xs) <= hi + 1e-6 and min(ys) >= la - 1e-6 and max(ys) <= ha + 1e-6


def test_label_rule_water_dry_and_nodata(tmp_path):
    # one pixel each: open water, vegetation, cloud (SCL 9), shadow (SCL 3)
    bands = {"B2": [500, 400, 3000, 300], "B3": [800, 600, 3000, 300], "B4": [600, 400, 3000, 300],
             "B8": [300, 3000, 3000, 300], "B11": [200, 1800, 3000, 300], "B12": [100, 1200, 3000, 300],
             "SCL": [6, 4, 9, 3]}
    x = np.array([bands[b] for b in L.S2_BANDS], np.int16).reshape(len(L.S2_BANDS), 1, 4)
    p = tmp_path / "s2.tif"
    with rasterio.open(p, "w", driver="GTiff", width=4, height=1, count=x.shape[0], dtype="int16",
                       crs="EPSG:32749", transform=rasterio.Affine(10, 0, 0, 0, -10, 0)) as d:
        d.write(x)
    assert L.make_label(p)[0].tolist() == [1, 0, -1, -1]


def test_scores_ignore_nodata():
    pred = np.array([1, 1, 0, 1], np.uint8)
    label = np.array([1, 0, 1, -1], np.int16)
    r = ev.score(pred, label, label >= 0)
    assert (r["tp"], r["fp"], r["fn"]) == (1, 1, 1)
    assert np.isclose(ev.metrics(1, 1, 1)["iou"], 1 / 3)


def test_label_v2_rules(tmp_path):
    # pixels: clear water, water on built-up, water on built-up that is JRC permanent, wet soil (MNDWI 0.05),
    # bright NIR (B8 0.2), clear land far from cloud
    n = 40
    b = {k: np.zeros((1, n), np.int16) for k in L.S2_BANDS}
    def px(i, b2, b3, b4, b8, b11, b12):
        for k, v in zip(["B2", "B3", "B4", "B8", "B11", "B12"], [b2, b3, b4, b8, b11, b12]):
            b[k][0, i] = v
    px(0, 500, 800, 600, 300, 200, 100)
    px(1, 500, 800, 600, 300, 200, 100)
    px(2, 500, 800, 600, 300, 200, 100)
    px(3, 500, 700, 600, 600, 630, 500)
    px(4, 500, 2600, 2100, 2000, 1200, 800)
    for i in range(5, n):
        px(i, 400, 600, 400, 3000, 1800, 1200)
    b["SCL"][:] = 4
    x = np.concatenate([b[k] for k in L.S2_BANDS]).reshape(len(L.S2_BANDS), 1, n)
    prof = dict(driver="GTiff", width=n, height=1, crs="EPSG:32749", transform=rasterio.Affine(10, 0, 0, 0, -10, 0))
    s2, aux, prob = tmp_path / "s2.tif", tmp_path / "aux.tif", tmp_path / "p.tif"
    with rasterio.open(s2, "w", **prof, count=x.shape[0], dtype="int16") as d:
        d.write(x)
    wc = np.full((1, n), 40, np.int16); wc[0, 1:3] = 50
    perm = np.zeros((1, n), np.int16); perm[0, 2] = 1
    with rasterio.open(aux, "w", **prof, count=2, dtype="int16") as d:
        d.write(np.concatenate([wc, perm]).reshape(2, 1, n))
    p = np.zeros((1, 1, n), np.int16); p[0, 0, n - 1] = 90      # one cloudy pixel at the far end
    with rasterio.open(prob, "w", **prof, count=1, dtype="int16") as d:
        d.write(p)
    lab, info = L.make_label_v2(s2, aux, prob)
    assert lab[0, :6].tolist() == [1, 0, 1, 0, 0, 0]
    assert (lab[0, n - 11:] == -1).all() and lab[0, n - 12] == 0     # cloud grown by 10 px (100 m)
    assert info["built_removed_px"] == 1 and info["usable"]


def test_label_v3_rules_and_approval_loader(tmp_path):
    n = 30
    b = {k: np.zeros((1, n), np.int16) for k in L.S2_BANDS}
    b["B3"][:] = 600; b["B11"][:] = 1800; b["B4"][:] = 400; b["B8"][:] = 3000   # land: MNDWI < 0
    b["B11"][0, 0:6] = 200            # a 6-px water patch
    b["B11"][0, 10:12] = 200          # a 2-px patch: removed (< 5 px)
    b["B11"][0, 15:21] = 200          # water on built-up: removed
    b["SCL"][:] = 4; b["SCL"][0, 29] = 9
    x = np.concatenate([b[k] for k in L.S2_BANDS]).reshape(len(L.S2_BANDS), 1, n)
    prof = dict(driver="GTiff", width=n, height=1, crs="EPSG:32749", transform=rasterio.Affine(10, 0, 0, 0, -10, 0))
    s2, aux = tmp_path / "s2.tif", tmp_path / "aux.tif"
    with rasterio.open(s2, "w", **prof, count=x.shape[0], dtype="int16") as d:
        d.write(x)
    wc = np.full((1, n), 40, np.int16); wc[0, 15:21] = 50
    with rasterio.open(aux, "w", **prof, count=2, dtype="int16") as d:
        d.write(np.concatenate([wc, np.zeros((1, n), np.int16)]).reshape(2, 1, n))
    lab, info = L.make_label_v3(s2, aux, None)
    assert lab[0, :6].tolist() == [1] * 6 and (lab[0, 10:12] == 0).all() and (lab[0, 15:19] == 0).all()
    assert (lab[0, 19:] == -1).all()          # SCL cloud at px 29 grown by 10 px
    assert info["small_patch_px_removed"] == 2
    csv = tmp_path / "approval.csv"
    csv.write_text("area,chip,kondisi,persen_air,persen_nodata,disetujui,catatan\n"
                   "demak,demak_1,before,1,2, Ya ,ok\ndemak,demak_1,during,1,2,,\n", encoding="utf-8")
    assert ev.load_approved(csv) == {("demak_1", "before")}
