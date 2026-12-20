"""Whole-area views of the upload examples: same box and km² as Case studies / Test a new area."""

import json
from pathlib import Path

import pytest
from PIL import Image

REPO = Path(__file__).resolve().parents[1]
ASSETS = REPO / "app" / "static" / "assets"
VIEWS = ASSETS / "whole_area.json"

pytestmark = pytest.mark.skipif(not VIEWS.exists(), reason="no whole-area views built")


def _views():
    return json.loads(VIEWS.read_text(encoding="utf-8"))


def test_three_examples_with_their_images():
    views = _views()
    assert [v["event"] for v in views] == ["demak_2024", "cirebon_2025", "kalsel_2021"]
    for v in views:
        for key in ("radar", "radar_before", "before", "during", "new", "receded", "locator"):
            p = ASSETS / v["images"][key].removeprefix("assets/")
            assert p.exists(), p
            assert max(Image.open(p).size) <= 1600, p


def test_box_and_km2_match_the_case_study():
    for v in _views():
        ev = json.loads((ASSETS / f"{v['event']}.json").read_text(encoding="utf-8"))
        assert v["bbox"] == ev["bbox"]
        change = next(c for c in ev["changes"] if c["file"] == v["images"]["case_change"])
        assert v["new_flood_km2"] == change["areas_km2"]["new flood water"]
        assert v["receded_km2"] == change["areas_km2"]["water receded"]
        row = next(r for r in ev["water_table"] if r["phase"] == v["phase"])
        if row.get("water_km2") is not None:
            assert v["all_water_km2"] == row["water_km2"]
        # the crop sits inside the box
        l, b, r, t = v["crop_bounds"]
        L, B, R, T = v["bbox"]
        assert L <= l < r <= R and B <= b < t <= T


def test_box_is_the_test_a_new_area_box():
    for v in _views():
        reg = json.loads((REPO / "data" / "regions" / v["region"] / "region.json").read_text(encoding="utf-8"))
        assert [round(x, 3) for x in reg["bbox"]] == [round(x, 3) for x in v["bbox"]]


def test_page_has_area_pills_quick_crops_and_three_tabs():
    js = (REPO / "app" / "static" / "app.js").read_text(encoding="utf-8")
    html = (REPO / "app" / "static" / "index.html").read_text(encoding="utf-8")
    # whole area: one pill per example; quick crop: small buttons under the drop box
    assert 'id="wa-pills"' in html and 'id="up-examples"' in html
    assert '"data-file": x.file' in js and "run(x)" in js
    for tab in ("before", "during", "new"):
        assert f'data-v="{tab}"' in html
    assert 'id="wa-rec"' in html and 'id="wa-go"' in html


def test_one_water_blue_and_receded_hidden_by_default():
    import numpy as np
    for v in _views():
        c = v["colors"]
        assert c["water"] == "#2F65A3" and c["new"] == "#C8553D"
        blue = np.array([0x2F, 0x65, 0xA3]); dry = np.array([0xF2, 0xEF, 0xE6])
        assert c["already"] == "#%02X%02X%02X" % tuple((0.25 * blue + 0.75 * dry).round().astype(int))
        for tab in ("before", "during"):
            cols = {tuple(x) for x in np.array(Image.open(ASSETS / v["images"][tab].removeprefix("assets/")).convert("RGB")).reshape(-1, 3)}
            assert (0x2F, 0x65, 0xA3) in cols and (0x1B, 0x3A, 0x5C) not in cols   # no second, darker blue
        new = {tuple(x) for x in np.array(Image.open(ASSETS / v["images"]["new"].removeprefix("assets/")).convert("RGB")).reshape(-1, 3)}
        assert (0xED, 0xA1, 0x00) not in new                                       # receded only in its overlay
    js = (REPO / "app" / "static" / "app.js").read_text(encoding="utf-8")
    assert "receded: false" in js
