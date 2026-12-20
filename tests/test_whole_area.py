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
        for key in ("radar", "all", "new", "locator"):
            p = ASSETS / v["images"][key].removeprefix("assets/")
            assert p.exists(), p
            assert max(Image.open(p).size) <= 1600, p


def test_box_and_km2_match_the_case_study():
    for v in _views():
        ev = json.loads((ASSETS / f"{v['event']}.json").read_text(encoding="utf-8"))
        assert v["bbox"] == ev["bbox"]
        change = next(c for c in ev["changes"] if c["file"] == v["images"]["new"])
        assert v["new_flood_km2"] == change["areas_km2"]["new flood water"]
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


def test_page_has_two_buttons_and_both_views():
    js = (REPO / "app" / "static" / "app.js").read_text(encoding="utf-8")
    html = (REPO / "app" / "static" / "index.html").read_text(encoding="utf-8")
    assert '_t("Try the crop (fast)")' in js and '_t("See the whole area")' in js
    assert 'data-v="all"' in html and 'data-v="new"' in html and 'id="wa-go"' in html
