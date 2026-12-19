"""The bilingual site: app/static/i18n/{en,id}.json against index.html and app.js (Indonesian by default)."""

import json
import re
from pathlib import Path

import pytest

STATIC = Path(__file__).resolve().parents[1] / "app" / "static"
SECTIONS = ("ui", "html", "attr", "data")


@pytest.fixture(scope="module")
def en():
    return json.loads((STATIC / "i18n" / "en.json").read_text(encoding="utf-8"))


@pytest.fixture(scope="module")
def id_():
    return json.loads((STATIC / "i18n" / "id.json").read_text(encoding="utf-8"))


@pytest.fixture(scope="module")
def html():
    return (STATIC / "index.html").read_text(encoding="utf-8")


@pytest.fixture(scope="module")
def js():
    return (STATIC / "app.js").read_text(encoding="utf-8")


def test_files_and_languages(en, id_):
    assert id_["lang"] == "id"
    for d in (en, id_):
        assert set(SECTIONS) <= set(d)
    assert not (STATIC / "i18n" / "id_draft.json").exists()


@pytest.mark.parametrize("section", SECTIONS)
def test_every_english_string_has_an_indonesian_translation(en, id_, section):
    missing = [k for k in en[section] if not str(id_[section].get(k, "")).strip()]
    assert not missing, missing[:10]
    assert not [k for k in id_[section] if k not in en[section]]


def test_placeholders_are_kept(id_):
    ph = re.compile(r"\{(\w+)\}")
    for k, v in id_["ui"].items():
        a = {x.lower() for x in ph.findall(k)}
        b = {x.lower() for x in ph.findall(v)}
        assert a == b, k


def test_page_markup_is_kept_in_translations(en, id_):
    for k, v in id_["html"].items():
        for attr in ("id", "data-term", "href"):
            assert sorted(re.findall(rf'{attr}="([^"]+)"', en["html"][k])) == sorted(re.findall(rf'{attr}="([^"]+)"', v)), k
        assert "<script" not in v.lower() and "javascript:" not in v.lower()


def test_page_keys_match_en_json(en, html):
    keys = set(re.findall(r'data-i18n="([^"]+)"', html))
    assert keys == set(en["html"]), (keys ^ set(en["html"]))
    attr_keys = {k for pairs in re.findall(r'data-i18n-attr="([^"]+)"', html) for k in re.findall(r"=([\w.]+)", pairs)}
    assert attr_keys == set(en["attr"])


def test_every_ui_literal_in_app_js_is_listed(en, js):
    lits = {json.loads(f'"{m}"') for m in re.findall(r'_t\("((?:[^"\\]|\\.)*)"', js)}
    assert not lits - set(en["ui"]), sorted(lits - set(en["ui"]))[:10]


def test_indonesian_is_the_default_and_there_is_a_switch(js, html):
    assert re.search(r'localStorage\.getItem\("lang"\)\s*\|\|\s*"id"', js)
    assert 'let lang = "id"' in js
    assert 'id="lang-switch"' in html and 'data-lang="id"' in html and 'data-lang="en"' in html


def test_patterns_translate_the_server_warnings(id_):
    pats = [(re.compile(p), out) for p, out in id_["patterns"]]
    samples = ["62% of the cells have elev outside Demak's range (-3–377); it was clipped, so treat the risk map with "
               "extra caution.",
               "No flooded cells in the radar map, so the risk maps can't be scored here.",
               "estimate: JRC occurrence >= 90% (no JRC file)"]
    for s in samples:
        hits = [(p, out) for p, out in pats if p.search(s)]
        assert hits, s
        m = hits[0][0].search(s)
        out = re.sub(r"\$(\d)", lambda g: m.group(int(g.group(1))), hits[0][1])
        assert "$" not in out and out != s


def test_indonesian_numbers_use_a_decimal_comma_in_static_text(id_):
    # decimals written in prose: 0,84 not 0.84. A point is only a thousands separator (5.000), never 0.xx or x.y(y)
    dec_point = re.compile(r"(?<![\w.,])0\.\d+|(?<![\w.,])\d+\.\d{1,2}(?![\d.])")
    plain = lambda v: re.sub(r"CC-BY[\w-]*[ -]?\d\.\d", "", re.sub(r"<[^>]+>", "", v))   # licence versions  # noqa: E731
    bad = [k for k, v in id_["html"].items() if dec_point.search(plain(v))]
    assert not bad, bad
