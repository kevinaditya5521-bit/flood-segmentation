"""Phase 11: Indonesian water labels in the style of Sen1Floods11 — for scoring only, never for training.

    python scripts/indo_labels.py dates     # S1–S2 pairs (≤ 2 days) before and during/after each flood
    python scripts/indo_labels.py chips     # 4 chips per area, same place on both dates (rule below)
    python scripts/indo_labels.py fetch     # S1 (VV, VH dB) and S2 chips, 512 × 512 px at 10 m, UTM
    python scripts/indo_labels.py label     # first label from S2 only, + review PNGs and QGIS files
    python scripts/indo_labels.py aux       # per chip: ESA WorldCover, JRC permanent water, s2cloudless (label v2)
    python scripts/indo_labels.py label2    # label v2 (stricter rule below) + 5-panel review PNGs with E1
    python scripts/indo_labels.py label3    # label v3, the last automatic version (rule below)
    python scripts/eval_indo_labels.py      # E1 and Otsu against the labels (rerun after correcting them)

Label v3 (last automatic version; v2 is kept as <chip>_<cond>_label_v2.tif). After v3 the automatic rule is no
longer changed; the next step is human correction.
- Water = MNDWI > 0. Built-up pixels (WorldCover 50) are never water, unless they are also JRC permanent water.
  There is no NDVI or NIR condition, and patches smaller than 5 pixels (8-connected) are removed.
- NoData = SCL cloud, shadow and cirrus (3, 8, 9, 10) grown by 100 m, plus SCL 0/1. s2cloudless is not used;
  for the reused Demak L1C scene, the raw SCL of the same acquisition is used.
- A chip is usable if NoData is at most 50%.

Label v2 (same chips and dates as v1; v1 is kept as <chip>_<cond>_label_v1.tif):
- Water = MNDWI > 0.1 and NDVI < 0.1 and B8 (NIR) < 0.15 reflectance.
  - MNDWI > 0.1 instead of 0: wet soil, dark asphalt and mixed paddy pixels sit just above 0. A small positive
    margin is a common choice for clear water.
  - NDVI < 0.1 instead of 0.2: open water is near or below 0. 0.1 still allows turbid or slightly
    algae-covered water, and drops sparse vegetation and young rice.
  - B8 < 0.15: water absorbs near-infrared and is usually below 0.05–0.10. Built surfaces, bright soil and
    vegetation are well above 0.15.
- Built-up pixels (ESA WorldCover 2021 class 50) are never water, unless they are also JRC permanent water
  (rivers and canals inside towns).
- NoData:
  - SCL cloud, shadow and cirrus (3, 8, 9, 10), or s2cloudless probability > 40%, grown by 100 m (10 px,
    circular), plus SCL 0/1 (no data, saturated).
  - A chip with more than 50% NoData is flagged "not usable" (tidak layak).

Everything goes to data/indo_labels/ (git-ignored) and outputs/indo_labels/ (review PNGs).

Local scenes first (user's rule):
- Before searching Earth Engine, the case-study scenes already on disk are checked.
- A local pair is reused if S1 and S2 are at most 2 days apart and the chips are clear.
- Only conditions without such a pair are searched in Earth Engine.
- Outcome:
  - Demak "after" (S1 2024-04-20 22:17 UTC, S2 2024-04-22 02:59 UTC, 1.2 days apart, orbit 76 descending) is
    reused. Its L1C bands and s2cloudless come from data/indonesia/demak_2024, resampled onto the UTM chip grid.
  - The other Demak pairs on disk are 3–6 days apart.
  - South Kalimantan's S2 on disk (24 Feb 2021) lacks B11/B12, which were never downloaded, so it cannot give an
    MNDWI label and is not reused.
  - Cirebon has no S2 on disk.
  - A reused L1C scene has no cloud-shadow layer. Shadows come from the SCL of the L2A version of the same
    acquisition (new, from Earth Engine), added to s2cloudless > 50.
- manifest.json says which inputs are reused and which are new.

Rules, fixed before any model was run:

- Dates.
  - An S1 GRD IW scene with VV and VH and an S2 L2A scene at most 2 days apart. The limit is never relaxed;
    a condition with no such pair is "not available".
  - "during/after": the qualifying pair closest to the flood peak, inside the flood window (receding allowed).
  - "before": the latest qualifying pair before the flood, at most one year before it, on the same S1
    relative orbit as "during/after" where one exists.
  - A pair qualifies if at least 6 grid cells of the box are clear (cloud + shadow < 20%) on the S2 scene.
- Chips.
  - The grid is 5120 m UTM cells (512 px at 10 m), snapped to multiples of 5120 m, fully inside the box.
  - Candidate cells are clear (< 20% cloud + shadow, SCL 3/8/9/10 or no data) on both S2 dates and have
    less than 50% JRC permanent water (no open-sea chips).
  - Water share is the S2 label rule (MNDWI > 0 and NDVI < 0.2) on the during/after date.
  - Three "water" chips: the cells with the most water on cropland, wetland and river banks, i.e. water on
    ESA WorldCover cropland (40), wetland (90) or within 500 m of JRC permanent water, among cells with
    3–60% water. Picked greedily, at least 2 cells (10 km) apart.
  - One "almost dry" chip: the clear land cell with the least water (< 1%), also 2 cells from the others.
  - E1 is never used to choose a date or a chip.
- Refinements, made after the first chip run (no model had been run yet):
  - Cirebon and South Kalimantan had no cell clear on both picked dates. So the dates are chosen jointly:
    the during/after candidate closest to the peak, then the most recent "before" candidate, taking the first
    combination with at least 4 cells that are clear on both. All candidates stay ≤ 2 days S1–S2.
  - If fewer than 3 cells have 3–60% water, the remaining water chips are the cells with ≥ 1% water that have
    the most water on cropland, wetland or river banks.
- First label (S2 only, no radar).
  - Water = MNDWI > 0 (Xu 2006) and NDVI < 0.2. MNDWI uses B3 and B11; B11 is 20 m, resampled bilinearly.
  - Cloud, cloud shadow, cirrus and missing data (SCL 0, 1, 3, 8, 9, 10) become NoData (−1).
  - The format is LabelHand: 1 water, 0 not water, −1 NoData, int16 GeoTIFF in the chip's UTM CRS.
"""

from __future__ import annotations

import datetime as dt
import json
import math
import sys
from pathlib import Path

import numpy as np

REPO = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO))

OUT = REPO / "data" / "indo_labels"
REVIEW = REPO / "outputs" / "indo_labels" / "review"
CELL = 5120          # m, 512 px at 10 m
MAX_DAYS = 2
MIN_CLEAR_CELLS = 6
CLOUD_MAX = 0.20
MNDWI_T, NDVI_T = 0.0, 0.2
S2_BANDS = ["B2", "B3", "B4", "B8", "B11", "B12", "SCL"]

AREAS = {
    "demak": {"bbox": [110.45, -7.15, 110.90, -6.70], "epsg": 32749, "flood": ("2024-02-08", "2024-04-30"),
              "peak": "2024-03-16", "note": "breach 1 on 8 Feb, the largest water on 16 Mar (wave 2), breach 2 on 17 Mar"},
    "cirebon": {"bbox": [108.35, -6.80, 108.80, -6.35], "epsg": 32749, "flood": ("2025-01-17", "2025-02-28"),
                "peak": "2025-01-18", "note": "17-18 Jan 2025 river floods"},
    "kalsel": {"bbox": [114.47, -3.62, 114.92, -3.17], "epsg": 32750, "flood": ("2021-01-10", "2021-02-28"),
               "peak": "2021-01-18", "note": "flooding from about 10 Jan 2021, peak 14-21 Jan"},
}


LOCAL = {
    "demak": {"during": {"s2_date": "2024-04-22", "s2_time": "2024-04-22T02:59", "s1_date": "2024-04-20", "s1_time": "2024-04-20T22:17",
                         "s1_orbit": 76, "s1_pass": "DESCENDING", "gap_days": 1.2, "source": "reused",
                         "s1_file": "data/indonesia/demak_2024/demak_2024_after_s1.tif",
                         "s2_file": "data/indonesia/demak_2024/demak_2024_after_s2.tif",
                         "s2cloud_file": "data/indonesia/demak_2024/demak_2024_after_s2cloud.tif",
                         "case_phase": "after", "s2_ids": ["(local L1C file)"], "s1_ids": ["(local file)"]}},
}
LOCAL_CHECKED = {
    "demak": "S1/S2 on disk: during 3.2 d, receding 6.2 d, during2 4.8 d apart (too far); after 1.2 d: reused. No S2 for 'before'.",
    "kalsel": "S2 on disk only for 24 Feb 2021 (1.8 d from S1 26 Feb), but without B11/B12 (never downloaded): not usable for MNDWI.",
    "cirebon": "No S2 on disk.",
}


def ee_init():
    from src.gee.export_indonesia import init_ee
    return init_ee("banjir-binus")


def grid_cells(area: dict):
    """5120 m UTM cells fully inside the box: list of (ix, iy, x0, y1) with (x0, y1) the top-left corner."""
    from rasterio.warp import transform
    lo, la, hi, ha = area["bbox"]
    xs, ys = transform("EPSG:4326", f"EPSG:{area['epsg']}", [lo, lo, hi, hi], [la, ha, la, ha])
    x_min, x_max = math.ceil(max(xs[0], xs[1]) / CELL) * CELL, math.floor(min(xs[2], xs[3]) / CELL) * CELL
    y_min, y_max = math.ceil(max(ys[0], ys[2]) / CELL) * CELL, math.floor(min(ys[1], ys[3]) / CELL) * CELL
    cells = []
    for iy, y1 in enumerate(range(int(y_max), int(y_min), -CELL)):
        for ix, x0 in enumerate(range(int(x_min), int(x_max), CELL)):
            cells.append((ix, iy, x0, y1))
    return cells


def cell_fc(ee, area, cells):
    proj = ee.Projection(f"EPSG:{area['epsg']}")
    return ee.FeatureCollection([ee.Feature(ee.Geometry.Rectangle([x0, y1 - CELL, x0 + CELL, y1], proj, False),
                                            {"ix": ix, "iy": iy}) for ix, iy, x0, y1 in cells])


def s2_masks(ee, img):
    scl = img.select("SCL")
    bad = scl.eq(0).Or(scl.eq(1)).Or(scl.eq(3)).Or(scl.eq(8)).Or(scl.eq(9)).Or(scl.eq(10))
    b3 = img.select("B3").toFloat()
    b11 = img.select("B11").toFloat().resample("bilinear")
    mndwi = b3.subtract(b11).divide(b3.add(b11))
    ndvi = img.normalizedDifference(["B8", "B4"])
    water = mndwi.gt(MNDWI_T).And(ndvi.lt(NDVI_T))
    return bad.unmask(1), water.unmask(0)


def daily_mosaics(ee, coll):
    """One mosaic per acquisition (passes split into granules or slices are joined), with its time."""
    times = coll.aggregate_array("system:time_start").getInfo()
    days = sorted({dt.datetime.utcfromtimestamp(t / 1000).strftime("%Y-%m-%d") for t in times})
    out = []
    for d in days:
        part = coll.filterDate(d, (dt.date.fromisoformat(d) + dt.timedelta(days=1)).isoformat())
        t0 = part.aggregate_min("system:time_start").getInfo()
        out.append({"date": d, "time": dt.datetime.utcfromtimestamp(t0 / 1000).strftime("%Y-%m-%dT%H:%M"),
                    "ids": part.aggregate_array("system:index").getInfo(), "img": part.mosaic().set("system:time_start", t0)})
    return out


def clear_cells(ee, area, fc, s2img) -> dict:
    bad, _ = s2_masks(ee, s2img)
    stats = bad.rename("bad").reduceRegions(fc, ee.Reducer.mean().setOutputs(["bad"]), scale=60).getInfo()
    return {(f["properties"]["ix"], f["properties"]["iy"]): f["properties"].get("bad", 1.0) for f in stats["features"]}


def find_dates(only: list[str] | None = None) -> dict:
    ee = ee_init()
    res = {}
    for name, a in AREAS.items():
        if only and name not in only:
            continue
        aoi = ee.Geometry.Rectangle(a["bbox"], "EPSG:4326", False)
        cells = grid_cells(a)
        fc = cell_fc(ee, a, cells)
        f0, f1 = (dt.date.fromisoformat(x) for x in a["flood"])
        peak = dt.date.fromisoformat(a["peak"])

        def s1_list(start, end):
            c = (ee.ImageCollection("COPERNICUS/S1_GRD").filterBounds(aoi).filterDate(str(start), str(end))
                 .filter(ee.Filter.eq("instrumentMode", "IW"))
                 .filter(ee.Filter.listContains("transmitterReceiverPolarisation", "VV"))
                 .filter(ee.Filter.listContains("transmitterReceiverPolarisation", "VH")))
            info = c.reduceColumns(ee.Reducer.toList(4), ["system:time_start", "relativeOrbitNumber_start",
                                                          "orbitProperties_pass", "system:index"]).get("list").getInfo()
            by = {}
            for t, orb, pas, idx in info:
                d = dt.datetime.utcfromtimestamp(t / 1000).strftime("%Y-%m-%d")
                k = (d, orb)
                by.setdefault(k, {"date": d, "orbit": orb, "pass": pas, "ids": [], "time": t})["ids"].append(idx)
            return sorted(by.values(), key=lambda r: r["date"])

        def s2_coll(start, end):
            return (ee.ImageCollection("COPERNICUS/S2_SR_HARMONIZED").filterBounds(aoi)
                    .filterDate(str(start), str(end)).filter(ee.Filter.lt("CLOUDY_PIXEL_PERCENTAGE", 80)))

        def pairs(start, end):
            s1 = s1_list(start - dt.timedelta(days=MAX_DAYS), end + dt.timedelta(days=MAX_DAYS))
            out = []
            for s2 in daily_mosaics(ee, s2_coll(start, end)):
                d2 = dt.date.fromisoformat(s2["date"])
                near = [r for r in s1 if abs((dt.date.fromisoformat(r["date"]) - d2).days) <= MAX_DAYS]
                if not near:
                    continue
                cl = clear_cells(ee, a, fc, s2["img"])
                n_clear = sum(v < CLOUD_MAX for v in cl.values())
                for r in near:
                    out.append({"s2_date": s2["date"], "s2_time": s2["time"], "s2_ids": s2["ids"], "s1_date": r["date"],
                                "s1_orbit": r["orbit"], "s1_pass": r["pass"], "s1_ids": r["ids"],
                                "gap_days": abs((dt.date.fromisoformat(r["date"]) - d2).days), "clear_cells": n_clear,
                                "n_cells": len(cl)})
            return out

        loc = LOCAL.get(name, {}).get("during")
        if loc:
            cl = clear_cells(ee, a, fc, s2_day(ee, aoi, loc["s2_date"]))
            d_pick = dict(loc, clear_cells=sum(v < CLOUD_MAX for v in cl.values()), n_cells=len(cl))
            during = [d_pick]
        else:
            during = [dict(p, source="new") for p in pairs(f0, f1) if p["clear_cells"] >= MIN_CLEAR_CELLS]
            during.sort(key=lambda p: (abs((dt.date.fromisoformat(p["s2_date"]) - peak).days), p["gap_days"], -p["clear_cells"]))
            d_pick = during[0] if during else None
        if d_pick:
            d_pick["days_from_peak"] = (dt.date.fromisoformat(d_pick["s2_date"]) - peak).days
        before_all = [dict(p, source="new") for p in pairs(f0 - dt.timedelta(days=365), f0 - dt.timedelta(days=1))
                      if p["clear_cells"] >= MIN_CLEAR_CELLS]
        same = [p for p in before_all if d_pick and p["s1_orbit"] == d_pick["s1_orbit"]]
        pool = same or before_all
        pool.sort(key=lambda p: (p["s2_date"], -p["gap_days"]), reverse=True)
        b_pick = pool[0] if pool else None
        res[name] = {"bbox": a["bbox"], "epsg": a["epsg"], "flood_window": a["flood"], "peak": a["peak"], "note": a["note"],
                     "during": d_pick, "before": b_pick, "before_same_orbit": bool(same), "local_check": LOCAL_CHECKED.get(name),
                     "candidates": {"during": during[:10], "before": pool[:10]}}
        for k in ("before", "during"):
            p = res[name][k]
            print(name, k, "not available" if p is None else
                  f"S2 {p['s2_date']} / S1 {p['s1_date']} (orbit {p['s1_orbit']} {p['s1_pass']}), gap {p['gap_days']} d, "
                  f"clear cells {p['clear_cells']}/{p['n_cells']}")
    OUT.mkdir(parents=True, exist_ok=True)
    for name, r in res.items():     # one file per area, so the areas can run in parallel; merged into dates.json
        (OUT / f"dates_{name}.json").write_text(json.dumps(r, indent=1), encoding="utf-8")
    merged = {n: json.loads((OUT / f"dates_{n}.json").read_text(encoding="utf-8")) for n in AREAS if (OUT / f"dates_{n}.json").exists()}
    (OUT / "dates.json").write_text(json.dumps(merged, indent=1), encoding="utf-8")
    return res


def s2_day(ee, aoi, day: str, bilinear_swir: bool = False):
    """S2 L2A mosaic of one day. With bilinear_swir, B11/B12 are resampled on each granule BEFORE mosaicking.

    Calling resample() on the mosaic itself is wrong: a mosaic has Earth Engine's default 1° projection, so
    the 20 m bands come out smoothed over about 100 km. That bug affected the first fetch of every Earth
    Engine chip (labels v1 and v2), and was found while checking label v3.
    """
    d = dt.date.fromisoformat(day)
    coll = (ee.ImageCollection("COPERNICUS/S2_SR_HARMONIZED").filterBounds(aoi)
            .filterDate(day, (d + dt.timedelta(days=1)).isoformat()))
    if bilinear_swir:
        coll = coll.map(lambda im: im.addBands(im.select(["B11", "B12"]).resample("bilinear"), overwrite=True))
    return coll.mosaic()


def s1_day(ee, aoi, day: str, orbit: int):
    d = dt.date.fromisoformat(day)
    return (ee.ImageCollection("COPERNICUS/S1_GRD").filterBounds(aoi).filterDate(day, (d + dt.timedelta(days=1)).isoformat())
            .filter(ee.Filter.eq("instrumentMode", "IW")).filter(ee.Filter.eq("relativeOrbitNumber_start", int(orbit)))
            .select(["VV", "VH"]).mosaic())


def pick_chips() -> dict:
    """Four cells per area by the rule in the module docstring; uses S2, JRC and WorldCover only."""
    ee = ee_init()
    dates = json.loads((OUT / "dates.json").read_text(encoding="utf-8"))
    res = {}
    for name, a in AREAS.items():
        dd = dates[name]
        if dd["during"] is None:
            res[name] = {"chips": [], "why": "no during/after pair"}
            continue
        aoi = ee.Geometry.Rectangle(a["bbox"], "EPSG:4326", False)
        cells = grid_cells(a)
        fc = cell_fc(ee, a, cells)
        # joint choice of the two dates: at least 4 cells clear on both (refinement in the docstring)
        cache = {}
        def clear_set(p):
            if p["s2_date"] not in cache:
                cl = clear_cells(ee, a, fc, s2_day(ee, aoi, p["s2_date"]))
                cache[p["s2_date"]] = {k for k, v in cl.items() if v < CLOUD_MAX}
            return cache[p["s2_date"]]
        combo = None
        for pd_ in dd["candidates"]["during"]:
            for pb in dd["candidates"]["before"]:
                if len(clear_set(pd_) & clear_set(pb)) >= 4:
                    combo = (pd_, pb)
                    break
            if combo:
                break
        if combo is None:
            res[name] = {"chips": [], "why": "no pair of dates with 4 cells clear on both"}
            dd["during"] = dd["before"] = None
            continue
        if (combo[0]["s2_date"], combo[1]["s2_date"]) != (dd["during"]["s2_date"], dd["before"]["s2_date"]):
            dd["dates_changed_for_common_clear"] = True
        dd["during"], dd["before"] = combo
        dd["common_clear_cells"] = len(clear_set(combo[0]) & clear_set(combo[1]))
        bad_d, water_d = s2_masks(ee, s2_day(ee, aoi, dd["during"]["s2_date"]))
        bad_b = s2_masks(ee, s2_day(ee, aoi, dd["before"]["s2_date"]))[0] if dd["before"] else bad_d
        from src.gee.export_indonesia import jrc_permanent_water
        perm = jrc_permanent_water()
        near = perm.focal_max(500, "circle", "meters")
        wc = ee.ImageCollection("ESA/WorldCover/v200").first().select("Map")
        pref = wc.eq(40).Or(wc.eq(90)).Or(near)
        valid = bad_d.Not()
        img = ee.Image.cat([bad_d.rename("bad_d"), bad_b.rename("bad_b"), perm.rename("perm"),
                            water_d.updateMask(valid).rename("water"), water_d.And(pref).updateMask(valid).rename("pref")])
        stats = img.reduceRegions(fc, ee.Reducer.mean(), scale=30).getInfo()["features"]
        rows = []
        for f in stats:
            q = f["properties"]
            if None in (q.get("bad_d"), q.get("bad_b"), q.get("water")):
                continue
            rows.append({"ix": q["ix"], "iy": q["iy"], "bad_during": q["bad_d"], "bad_before": q["bad_b"], "perm": q["perm"],
                         "water": q["water"], "pref_water": q.get("pref") or 0.0})
        ok = [r for r in rows if r["bad_during"] < CLOUD_MAX and r["bad_before"] < CLOUD_MAX and r["perm"] < 0.5]
        far = lambda r, chosen: all(max(abs(r["ix"] - c["ix"]), abs(r["iy"] - c["iy"])) >= 2 for c in chosen)
        chosen = []
        for r in sorted([r for r in ok if 0.03 <= r["water"] <= 0.60], key=lambda r: -r["pref_water"]):
            if len(chosen) < 3 and far(r, chosen):
                chosen.append(dict(r, kind="water"))
        for r in sorted([r for r in ok if 0.01 <= r["water"] < 0.03 or r["water"] > 0.60], key=lambda r: -r["pref_water"]):
            if len(chosen) < 3 and r["water"] <= 0.60 and far(r, chosen):
                chosen.append(dict(r, kind="water", fallback_1pct=True))
        for r in sorted([r for r in ok if r["water"] < 0.01], key=lambda r: r["water"]):
            if far(r, chosen):
                chosen.append(dict(r, kind="dry"))
                break
        cell = {(ix, iy): (x0, y1) for ix, iy, x0, y1 in cells}
        for i, c in enumerate(chosen):
            c["id"] = f"{name}_{i + 1}"
            c["x0"], c["y1"] = cell[(c["ix"], c["iy"])]
        res[name] = {"chips": chosen, "n_candidates": len(ok), "n_cells": len(rows)}
        print(name, f"{len(ok)} clear cells;", [(c["id"], c["kind"], round(c["water"], 3), round(c["pref_water"], 3)) for c in chosen])
    (OUT / "chips.json").write_text(json.dumps(res, indent=1), encoding="utf-8")
    (OUT / "dates.json").write_text(json.dumps(dates, indent=1), encoding="utf-8")
    return res


def fetch() -> None:
    ee = ee_init()
    from src.gee.export_indonesia import fetch_to_geotiff
    dates = json.loads((OUT / "dates.json").read_text(encoding="utf-8"))
    chips = json.loads((OUT / "chips.json").read_text(encoding="utf-8"))
    for name, a in AREAS.items():
        aoi = ee.Geometry.Rectangle(a["bbox"], "EPSG:4326", False)
        for cond in ("before", "during"):
            p = dates[name][cond]
            if p is None:
                continue
            if p.get("source") == "reused":
                fetch_local(ee, a, aoi, p, chips[name]["chips"], OUT / name, cond, fetch_to_geotiff)
                continue
            s1 = s1_day(ee, aoi, p["s1_date"], p["s1_orbit"]).toFloat().unmask(-9999, False)
            s2r = s2_day(ee, aoi, p["s2_date"], bilinear_swir=True)
            s2 = s2r.select(S2_BANDS).toInt16().unmask(0, False)
            for c in chips[name]["chips"]:
                tr = [10, 0, c["x0"], 0, -10, c["y1"]]
                d = OUT / name
                if "--s2-only" not in sys.argv:
                    fetch_to_geotiff(s1, d / f"{c['id']}_{cond}_s1.tif", tr, (512, 512), tile=512, nodata=-9999,
                                     crs=f"EPSG:{a['epsg']}", descriptions=["VV", "VH"])
                fetch_to_geotiff(s2, d / f"{c['id']}_{cond}_s2.tif", tr, (512, 512), tile=512, nodata=0,
                                 crs=f"EPSG:{a['epsg']}", descriptions=S2_BANDS)
                print("fetched", c["id"], cond)


def fetch_local(ee, a, aoi, p, chips, d: Path, cond: str, fetch_to_geotiff) -> None:
    """Reused scene: local S1 and L1C bands resampled onto the UTM chip (bilinear); cloud = SCL of the same
    acquisition's L2A (new, Earth Engine) or s2cloudless > 50 from the local file (shown as SCL 9)."""
    import rasterio
    from rasterio.warp import Resampling, reproject
    crs = f"EPSG:{a['epsg']}"
    for c in chips:
        tr = rasterio.Affine(10, 0, c["x0"], 0, -10, c["y1"])

        def warp(path, bands, method, nodata):
            with rasterio.open(REPO / path) as s:
                names = [x.split(" ")[0] for x in s.descriptions]
                out = np.zeros((len(bands), 512, 512), np.float32)
                for i, b in enumerate(bands):
                    reproject(rasterio.band(s, names.index(b) + 1), out[i], dst_transform=tr, dst_crs=crs,
                              resampling=method, src_nodata=nodata, dst_nodata=nodata)
            return out
        s1 = warp(p["s1_file"], ["VV", "VH"], Resampling.bilinear, -9999.0)
        s2 = warp(p["s2_file"], ["B2", "B3", "B4", "B8", "B11", "B12"], Resampling.bilinear, 0)
        cp = warp(p["s2cloud_file"], ["probability"], Resampling.nearest, None)[0]
        scl_path = d / f"{c['id']}_{cond}_scl.tif"
        fetch_to_geotiff(s2_day(ee, aoi, p["s2_date"]).select("SCL").toInt16().unmask(0, False), scl_path,
                         [10, 0, c["x0"], 0, -10, c["y1"]], (512, 512), tile=512, nodata=0, crs=crs, descriptions=["SCL"])
        with rasterio.open(scl_path) as s:
            scl = s.read(1).astype(np.float32)
        scl[cp > 50] = 9
        d.mkdir(parents=True, exist_ok=True)
        base = dict(driver="GTiff", width=512, height=512, crs=crs, transform=tr, compress="deflate")
        with rasterio.open(d / f"{c['id']}_{cond}_s1.tif", "w", **base, count=2, dtype="float32", nodata=-9999) as dst:
            dst.write(s1); dst.descriptions = ("VV", "VH")
        with rasterio.open(d / f"{c['id']}_{cond}_s2.tif", "w", **base, count=7, dtype="int16", nodata=0) as dst:
            dst.write(np.concatenate([s2, scl[None]]).round().astype(np.int16)); dst.descriptions = tuple(S2_BANDS)
        print("reused", c["id"], cond)


def make_label(s2_path: Path) -> np.ndarray:
    import rasterio
    with rasterio.open(s2_path) as s:
        x = s.read().astype(np.float32)
    b = {k: x[i] for i, k in enumerate(S2_BANDS)}
    with np.errstate(invalid="ignore", divide="ignore"):
        mndwi = (b["B3"] - b["B11"]) / (b["B3"] + b["B11"])
        ndvi = (b["B8"] - b["B4"]) / (b["B8"] + b["B4"])
    lab = ((mndwi > MNDWI_T) & (ndvi < NDVI_T)).astype(np.int16)
    scl = b["SCL"].astype(int)
    bad = np.isin(scl, [0, 1, 3, 8, 9, 10]) | ~np.isfinite(mndwi) | ~np.isfinite(ndvi)
    lab[bad] = -1
    return lab


def _rgb(b, keys, scale=3000.0):
    return np.clip(np.stack([b[k] for k in keys], -1) / scale, 0, 1)


def labels_and_review() -> None:
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    import rasterio
    dates = json.loads((OUT / "dates.json").read_text(encoding="utf-8"))
    chips = json.loads((OUT / "chips.json").read_text(encoding="utf-8"))
    REVIEW.mkdir(parents=True, exist_ok=True)
    summary = []
    for name in AREAS:
        side = []
        for c in chips[name]["chips"]:
            row = {}
            for cond in ("before", "during"):
                p = dates[name][cond]
                s2p = OUT / name / f"{c['id']}_{cond}_s2.tif"
                if p is None or not s2p.exists():
                    continue
                lab = make_label(s2p)
                with rasterio.open(s2p) as s:
                    prof = s.profile
                    x = s.read().astype(np.float32)
                with rasterio.open(OUT / name / f"{c['id']}_{cond}_s1.tif") as s:
                    vh = s.read(2).astype(np.float32)
                vh[vh <= -9999] = np.nan
                lp = dict(prof, count=1, dtype="int16", nodata=-1)
                with rasterio.open(OUT / name / f"{c['id']}_{cond}_label.tif", "w", **lp) as dst:
                    dst.write(lab, 1)
                b = {k: x[i] for i, k in enumerate(S2_BANDS)}
                tc, fcol = _rgb(b, ["B4", "B3", "B2"]), _rgb(b, ["B12", "B8", "B4"], 4000.0)
                over = tc.copy()
                over[lab == 1] = np.array([0x2F, 0x65, 0xA3]) / 255
                over[lab == -1] = 0.62
                valid = lab >= 0
                wpct = 100 * (lab == 1).sum() / max(1, valid.sum())
                title = (f"{name} · {c['id']} ({c['kind']}) · {cond} · S1 {p['s1_date']} · S2 {p['s2_date']} · "
                         f"gap {p['gap_days']} d · water {wpct:.1f}% · NoData {100 * (~valid).mean():.1f}%")
                fig, ax = plt.subplots(1, 4, figsize=(16, 4.6))
                ax[0].imshow(tc); ax[0].set_title("S2 true colour")
                ax[1].imshow(fcol); ax[1].set_title("S2 false colour B12-B8-B4")
                ax[2].imshow(np.clip((vh + 25) / 20, 0, 1), cmap="gray"); ax[2].set_title("S1 VH (dB, −25..−5)")
                ax[3].imshow(over); ax[3].set_title("first label: blue water, grey NoData")
                for q in ax:
                    q.set_axis_off()
                fig.suptitle(title, fontsize=10)
                fig.tight_layout()
                fig.savefig(REVIEW / f"{c['id']}_{cond}.png", dpi=60)
                plt.close(fig)
                row[cond] = over
                summary.append({"area": name, "chip": c["id"], "kind": c["kind"], "cond": cond, "water_pct": round(wpct, 2),
                                "nodata_pct": round(100 * (~valid).mean(), 2)})
            side.append((c, row))
        if side:
            fig, ax = plt.subplots(len(side), 2, figsize=(7, 3.4 * len(side)), squeeze=False)
            for i, (c, row) in enumerate(side):
                for j, cond in enumerate(("before", "during")):
                    p = dates[name][cond]
                    if cond in row:
                        ax[i, j].imshow(row[cond])
                    ax[i, j].set_title(f"{c['id']} · {cond} · S2 {p['s2_date'] if p else 'not available'}", fontsize=8)
                    ax[i, j].set_axis_off()
            fig.tight_layout()
            fig.savefig(REVIEW / f"{name}_before_vs_during.png", dpi=60)
            plt.close(fig)
    (OUT / "label_summary.json").write_text(json.dumps(summary, indent=1), encoding="utf-8")
    manifest = {"purpose": "benchmark only; never used for training", "label_rule": {
        "water": f"MNDWI (B3, B11) > {MNDWI_T} and NDVI (B8, B4) < {NDVI_T}", "nodata": "SCL 0, 1, 3, 8, 9, 10 (and s2cloudless > 50 for reused L1C)",
        "values": "1 water, 0 not water, -1 NoData (LabelHand format)", "radar_used": False},
        "chip": "512 x 512 px at 10 m, 5120 m UTM cells", "max_s1_s2_gap_days": MAX_DAYS, "areas": {}}
    for name in AREAS:
        dd = dates[name]
        manifest["areas"][name] = {
            "local_check": dd.get("local_check"), "epsg": dd["epsg"], "flood_window": dd["flood_window"], "peak": dd["peak"],
            "conditions": {k: (None if dd[k] is None else {x: dd[k].get(x) for x in (
                "source", "s1_date", "s1_time", "s1_orbit", "s1_pass", "s1_ids", "s2_date", "s2_time", "s2_ids", "gap_days",
                "days_from_peak", "clear_cells", "n_cells", "s1_file", "s2_file", "s2cloud_file")}) or "not available"
                for k in ("before", "during")},
            "before_same_orbit": dd.get("before_same_orbit"),
            "chips": chips[name]["chips"]}
    (OUT / "manifest.json").write_text(json.dumps(manifest, indent=1), encoding="utf-8")
    (OUT / "README_QGIS.md").write_text(QGIS_README, encoding="utf-8")
    for r in summary:
        print(r)


MNDWI2, NDVI2, NIR2 = 0.1, 0.1, 1500        # label v2; NIR in S2 digital numbers (reflectance × 10000)
CLOUD_P2, GROW_PX, MAX_NODATA = 40, 10, 0.5


def aux() -> None:
    """WorldCover, JRC permanent water and s2cloudless on each chip's grid, for both conditions."""
    ee = ee_init()
    from src.gee.export_indonesia import fetch_to_geotiff, jrc_permanent_water
    dates = json.loads((OUT / "dates.json").read_text(encoding="utf-8"))
    chips = json.loads((OUT / "chips.json").read_text(encoding="utf-8"))
    wc = ee.ImageCollection("ESA/WorldCover/v200").first().select("Map").toInt16().rename("worldcover")
    perm = jrc_permanent_water().toInt16().rename("jrc_permanent")
    for name, a in AREAS.items():
        aoi = ee.Geometry.Rectangle(a["bbox"], "EPSG:4326", False)
        for c in chips[name]["chips"]:
            tr = [10, 0, c["x0"], 0, -10, c["y1"]]
            crs = f"EPSG:{a['epsg']}"
            fetch_to_geotiff(ee.Image.cat([wc, perm]), OUT / name / f"{c['id']}_aux.tif", tr, (512, 512), tile=512,
                             crs=crs, descriptions=["worldcover", "jrc_permanent"])
            for cond in ("before", "during"):
                p = dates[name][cond]
                if p is None:
                    continue
                d0 = dt.date.fromisoformat(p["s2_date"])
                prob = (ee.ImageCollection("COPERNICUS/S2_CLOUD_PROBABILITY").filterBounds(aoi)
                        .filterDate(str(d0), str(d0 + dt.timedelta(days=1))).mosaic().select("probability")
                        .toInt16().unmask(0, False))
                fetch_to_geotiff(prob, OUT / name / f"{c['id']}_{cond}_cloudprob.tif", tr, (512, 512), tile=512,
                                 crs=crs, descriptions=["probability"])
            print("aux", c["id"])


def make_label_v2(s2_path: Path, aux_path: Path, prob_path: Path) -> tuple[np.ndarray, dict]:
    import rasterio
    from scipy.ndimage import binary_dilation
    with rasterio.open(s2_path) as s:
        x = s.read().astype(np.float32)
    with rasterio.open(aux_path) as s:
        wc, perm = s.read(1), s.read(2)
    with rasterio.open(prob_path) as s:
        prob = s.read(1)
    b = {k: x[i] for i, k in enumerate(S2_BANDS)}
    with np.errstate(invalid="ignore", divide="ignore"):
        mndwi = (b["B3"] - b["B11"]) / (b["B3"] + b["B11"])
        ndvi = (b["B8"] - b["B4"]) / (b["B8"] + b["B4"])
    water = (mndwi > MNDWI2) & (ndvi < NDVI2) & (b["B8"] < NIR2)
    built = (wc == 50) & (perm != 1)
    removed_built = int((water & built).sum())
    water &= ~built
    scl = b["SCL"].astype(int)
    cloud = np.isin(scl, [3, 8, 9, 10]) | (prob > CLOUD_P2)
    yy, xx = np.mgrid[-GROW_PX:GROW_PX + 1, -GROW_PX:GROW_PX + 1]
    cloud = binary_dilation(cloud, structure=(yy ** 2 + xx ** 2) <= GROW_PX ** 2)
    bad = cloud | np.isin(scl, [0, 1]) | ~np.isfinite(mndwi) | ~np.isfinite(ndvi)
    lab = water.astype(np.int16)
    lab[bad] = -1
    nod = float(bad.mean())
    return lab, {"nodata_frac": nod, "usable": nod <= MAX_NODATA, "built_removed_px": removed_built}


def labels_v2() -> None:
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    import rasterio
    from src import region as rg
    from src.predict import load_runs
    e1 = load_runs([REPO / "outputs" / f"e1_unet_s1_s{s}" for s in (42, 0, 1)], None)
    dates = json.loads((OUT / "dates.json").read_text(encoding="utf-8"))
    chips = json.loads((OUT / "chips.json").read_text(encoding="utf-8"))
    for old in REVIEW.glob("*.png"):
        old.unlink()
    summary = []
    for name in AREAS:
        side = []
        for c in chips[name]["chips"]:
            row = {}
            for cond in ("before", "during"):
                p = dates[name][cond]
                s2p = OUT / name / f"{c['id']}_{cond}_s2.tif"
                if p is None or not s2p.exists():
                    continue
                lab_path = OUT / name / f"{c['id']}_{cond}_label.tif"
                v1_path = OUT / name / f"{c['id']}_{cond}_label_v1.tif"
                if not v1_path.exists():
                    lab_path.replace(v1_path)
                with rasterio.open(v1_path) as s:
                    v1 = s.read(1)
                    prof = s.profile
                lab, info = make_label_v2(s2p, OUT / name / f"{c['id']}_aux.tif", OUT / name / f"{c['id']}_{cond}_cloudprob.tif")
                with rasterio.open(lab_path, "w", **prof) as dst:
                    dst.write(lab, 1)
                s1p = OUT / name / f"{c['id']}_{cond}_s1.tif"
                pred = rg.water_mask(e1, s1p)
                with rasterio.open(s2p) as s:
                    x = s.read().astype(np.float32)
                with rasterio.open(s1p) as s:
                    vh = s.read(2).astype(np.float32)
                vh[vh <= -9999] = np.nan
                b = {k: x[i] for i, k in enumerate(S2_BANDS)}
                tc, fcol = _rgb(b, ["B4", "B3", "B2"]), _rgb(b, ["B12", "B8", "B4"], 4000.0)
                blue, grey = np.array([0x2F, 0x65, 0xA3]) / 255, 0.62

                def overlay(mask, nod):
                    o = tc.copy()
                    o[mask] = blue
                    o[nod] = grey
                    return o
                pct = lambda m, v: 100 * float((m & v).sum()) / max(1, int(v.sum()))
                v_ok, v1_ok = lab >= 0, v1 >= 0
                w2, w1 = pct(lab == 1, v_ok), pct(v1 == 1, v1_ok)
                flag = "" if info["usable"] else " · NOT USABLE (NoData > 50%)"
                title = (f"{name} · {c['id']} ({c['kind']}) · {cond} · S1 {p['s1_date']} · S2 {p['s2_date']} · gap {p['gap_days']} d · "
                         f"label v2 water {w2:.1f}% (v1 {w1:.1f}%) · NoData {100 * info['nodata_frac']:.1f}%{flag}")
                fig, ax = plt.subplots(1, 5, figsize=(20, 4.7))
                ax[0].imshow(tc); ax[0].set_title("S2 true colour")
                ax[1].imshow(fcol); ax[1].set_title("S2 false colour B12-B8-B4")
                ax[2].imshow(np.clip((vh + 25) / 20, 0, 1), cmap="gray"); ax[2].set_title("S1 VH (dB, −25..−5)")
                ax[3].imshow(overlay(lab == 1, lab == -1)); ax[3].set_title("label v2 (automatic): blue water, grey NoData")
                ax[4].imshow(overlay(pred == 1, pred == 255)); ax[4].set_title("E1 prediction (radar), for comparison")
                for q in ax:
                    q.set_axis_off()
                fig.suptitle(title, fontsize=10)
                fig.tight_layout()
                fig.savefig(REVIEW / f"{c['id']}_{cond}.png", dpi=55)
                plt.close(fig)
                row[cond] = overlay(lab == 1, lab == -1)
                summary.append({"area": name, "chip": c["id"], "kind": c["kind"], "cond": cond, "water_v1_pct": round(w1, 2),
                                "water_v2_pct": round(w2, 2), "nodata_v1_pct": round(100 * float((~v1_ok).mean()), 2),
                                "nodata_v2_pct": round(100 * info["nodata_frac"], 2), "usable": info["usable"],
                                "built_removed_px": info["built_removed_px"]})
                print(summary[-1])
            side.append((c, row))
        if side:
            fig, ax = plt.subplots(len(side), 2, figsize=(7, 3.4 * len(side)), squeeze=False)
            for i, (c, row) in enumerate(side):
                for j, cond in enumerate(("before", "during")):
                    p = dates[name][cond]
                    if cond in row:
                        ax[i, j].imshow(row[cond])
                    ax[i, j].set_title(f"{c['id']} · {cond} · S2 {p['s2_date'] if p else 'not available'} · label v2", fontsize=8)
                    ax[i, j].set_axis_off()
            fig.tight_layout()
            fig.savefig(REVIEW / f"{name}_before_vs_during.png", dpi=55)
            plt.close(fig)
    (OUT / "label_summary_v2.json").write_text(json.dumps(summary, indent=1), encoding="utf-8")
    m = json.loads((OUT / "manifest.json").read_text(encoding="utf-8"))
    m["label_rule_v2"] = {"water": f"MNDWI > {MNDWI2} and NDVI < {NDVI2} and B8 < {NIR2 / 10000} reflectance; "
                                   "ESA WorldCover 50 (built-up) excluded unless JRC permanent water",
                          "nodata": f"SCL 3/8/9/10 or s2cloudless > {CLOUD_P2}%, grown by {GROW_PX * 10} m; SCL 0/1",
                          "not_usable": f"NoData > {int(MAX_NODATA * 100)}%", "v1_kept_as": "<chip>_<cond>_label_v1.tif"}
    m["label_summary_v2"] = summary
    (OUT / "manifest.json").write_text(json.dumps(m, indent=1), encoding="utf-8")


MIN_PATCH = 5


def make_label_v3(s2_path: Path, aux_path: Path, scl_path: Path | None) -> tuple[np.ndarray, dict]:
    import rasterio
    from scipy.ndimage import binary_dilation, label as cc_label
    with rasterio.open(s2_path) as s:
        x = s.read().astype(np.float32)
    with rasterio.open(aux_path) as s:
        wc, perm = s.read(1), s.read(2)
    b = {k: x[i] for i, k in enumerate(S2_BANDS)}
    scl = b["SCL"].astype(int)
    if scl_path is not None and Path(scl_path).exists():      # reused L1C scene: raw SCL, without s2cloudless
        with rasterio.open(scl_path) as s:
            scl = s.read(1).astype(int)
    with np.errstate(invalid="ignore", divide="ignore"):
        mndwi = (b["B3"] - b["B11"]) / (b["B3"] + b["B11"])
    water = mndwi > 0
    built = (wc == 50) & (perm != 1)
    removed_built = int((water & built).sum())
    water &= ~built
    lab_cc, n = cc_label(water, structure=np.ones((3, 3), bool))
    sizes = np.bincount(lab_cc.ravel())
    small = (sizes < MIN_PATCH)
    small[0] = False
    removed_small = int(small[lab_cc].sum())
    water &= ~small[lab_cc]
    yy, xx = np.mgrid[-GROW_PX:GROW_PX + 1, -GROW_PX:GROW_PX + 1]
    cloud = binary_dilation(np.isin(scl, [3, 8, 9, 10]), structure=(yy ** 2 + xx ** 2) <= GROW_PX ** 2)
    bad = cloud | np.isin(scl, [0, 1]) | ~np.isfinite(mndwi)
    lab = water.astype(np.int16)
    lab[bad] = -1
    nod = float(bad.mean())
    return lab, {"nodata_frac": nod, "usable": nod <= MAX_NODATA, "built_removed_px": removed_built,
                 "small_patch_px_removed": removed_small}


def labels_v3() -> None:
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    import rasterio
    from src import region as rg
    from src.predict import load_runs
    e1 = load_runs([REPO / "outputs" / f"e1_unet_s1_s{s}" for s in (42, 0, 1)], None)
    dates = json.loads((OUT / "dates.json").read_text(encoding="utf-8"))
    chips = json.loads((OUT / "chips.json").read_text(encoding="utf-8"))
    WITH = REVIEW.parent / "review_with_model"
    for d in (REVIEW, WITH):
        d.mkdir(parents=True, exist_ok=True)
        for old in d.glob("*.png"):
            old.unlink()
    summary = []
    for name in AREAS:
        side = []
        for c in chips[name]["chips"]:
            row = {}
            for cond in ("before", "during"):
                p = dates[name][cond]
                s2p = OUT / name / f"{c['id']}_{cond}_s2.tif"
                if p is None or not s2p.exists():
                    continue
                lab_path = OUT / name / f"{c['id']}_{cond}_label.tif"
                v2_path = OUT / name / f"{c['id']}_{cond}_label_v2.tif"
                if not v2_path.exists():
                    lab_path.replace(v2_path)
                with rasterio.open(v2_path) as s:
                    prof = s.profile
                scl_raw = OUT / name / f"{c['id']}_{cond}_scl.tif" if p.get("source") == "reused" else None
                lab, info = make_label_v3(s2p, OUT / name / f"{c['id']}_aux.tif", scl_raw)
                with rasterio.open(lab_path, "w", **prof) as dst:
                    dst.write(lab, 1)
                s1p = OUT / name / f"{c['id']}_{cond}_s1.tif"
                with rasterio.open(s2p) as s:
                    x = s.read().astype(np.float32)
                with rasterio.open(s1p) as s:
                    vh = s.read(2).astype(np.float32)
                vh[vh <= -9999] = np.nan
                b = {k: x[i] for i, k in enumerate(S2_BANDS)}
                tc, fcol = _rgb(b, ["B4", "B3", "B2"]), _rgb(b, ["B12", "B8", "B4"], 4000.0)
                blue, grey = np.array([0x2F, 0x65, 0xA3]) / 255, 0.62

                def overlay(mask, nod):
                    o = tc.copy()
                    o[mask] = blue
                    o[nod] = grey
                    return o
                valid = lab >= 0
                w3 = 100 * float((lab == 1).sum()) / max(1, int(valid.sum()))
                flag = "" if info["usable"] else " · NOT USABLE (NoData > 50%)"
                title = (f"{name} · {c['id']} ({c['kind']}) · {cond} · S1 {p['s1_date']} · S2 {p['s2_date']} · gap {p['gap_days']} d · "
                         f"label v3 water {w3:.1f}% · NoData {100 * info['nodata_frac']:.1f}%{flag}")
                panels = [(tc, "S2 true colour"), (fcol, "S2 false colour B12-B8-B4"),
                          (np.clip((vh + 25) / 20, 0, 1), "S1 VH (dB, −25..−5)"),
                          (overlay(lab == 1, lab == -1), "label v3 (automatic): blue water, grey NoData")]
                pred = rg.water_mask(e1, s1p)
                for folder, extra in ((REVIEW, []), (WITH, [(overlay(pred == 1, pred == 255), "E1 prediction (radar)")])):
                    pp = panels + extra
                    fig, ax = plt.subplots(1, len(pp), figsize=(4 * len(pp), 4.7))
                    for q, (im, t) in zip(ax, pp):
                        q.imshow(im, cmap="gray" if im.ndim == 2 else None); q.set_title(t); q.set_axis_off()
                    fig.suptitle(title, fontsize=10)
                    fig.tight_layout()
                    fig.savefig(folder / f"{c['id']}_{cond}.png", dpi=55)
                    plt.close(fig)
                row[cond] = overlay(lab == 1, lab == -1)
                summary.append({"area": name, "chip": c["id"], "kind": c["kind"], "cond": cond, "water_v3_pct": round(w3, 2),
                                "nodata_v3_pct": round(100 * info["nodata_frac"], 2), "usable": info["usable"],
                                "built_removed_px": info["built_removed_px"], "small_patch_px_removed": info["small_patch_px_removed"]})
                print(summary[-1])
            side.append((c, row))
        if side:
            fig, ax = plt.subplots(len(side), 2, figsize=(7, 3.4 * len(side)), squeeze=False)
            for i, (c, row) in enumerate(side):
                for j, cond in enumerate(("before", "during")):
                    p = dates[name][cond]
                    if cond in row:
                        ax[i, j].imshow(row[cond])
                    ax[i, j].set_title(f"{c['id']} · {cond} · S2 {p['s2_date'] if p else 'not available'} · label v3", fontsize=8)
                    ax[i, j].set_axis_off()
            fig.tight_layout()
            fig.savefig(REVIEW / f"{name}_before_vs_during.png", dpi=55)
            plt.close(fig)
    (OUT / "label_summary_v3.json").write_text(json.dumps(summary, indent=1), encoding="utf-8")
    m = json.loads((OUT / "manifest.json").read_text(encoding="utf-8"))
    m["label_rule_v3"] = {"water": "MNDWI > 0; ESA WorldCover 50 (built-up) excluded unless JRC permanent water; "
                                   f"patches < {MIN_PATCH} px (8-connected) removed; no NDVI or NIR condition",
                          "nodata": f"SCL 3/8/9/10 grown by {GROW_PX * 10} m, plus SCL 0/1; s2cloudless not used",
                          "usable": f"NoData <= {int(MAX_NODATA * 100)}%", "v2_kept_as": "<chip>_<cond>_label_v2.tif",
                          "final_automatic_version": True}
    m["label_summary_v3"] = summary
    (OUT / "manifest.json").write_text(json.dumps(m, indent=1), encoding="utf-8")
    (OUT / "README_QGIS.md").write_text(QGIS_README, encoding="utf-8")


def approval_sheet() -> Path:
    """data/indo_labels/approval.csv: one row per usable v3 chip-date, 'disetujui' and 'catatan' left empty.

    An existing sheet is never overwritten, so team decisions are not lost.
    """
    import csv
    path = OUT / "approval.csv"
    if path.exists():
        print(path, "exists; left unchanged")
        return path
    rows = [r for r in json.loads((OUT / "label_summary_v3.json").read_text(encoding="utf-8")) if r["usable"]]
    with open(path, "w", newline="", encoding="utf-8") as f:
        w = csv.writer(f)
        w.writerow(["area", "chip", "kondisi", "persen_air", "persen_nodata", "disetujui", "catatan"])
        for r in rows:
            w.writerow([r["area"], r["chip"], r["cond"], f"{r['water_v3_pct']:.2f}", f"{r['nodata_v3_pct']:.2f}", "", ""])
    print(path, len(rows), "rows")
    return path


QGIS_README = """# Correcting the Indonesian water labels in QGIS

Each chip has, per condition (before, during):
- `<chip>_<cond>_s2.tif`: Sentinel-2 L2A bands B2, B3, B4, B8, B11, B12, SCL at 10 m, in UTM;
- `<chip>_<cond>_s1.tif`: Sentinel-1 VV, VH in dB (−9999 = NoData). Look at it only to check, never to draw
  from: the labels must stay independent of radar;
- `<chip>_<cond>_label.tif`: the label, 1 = water, 0 = not water, −1 = NoData (the Sen1Floods11 LabelHand format).

## Steps
1. Open the S2 file. Show it in true colour (Red = band 3 B4, Green = band 2 B3, Blue = band 1 B2, values
   0–3000), and also as B12-B8-B4 (bands 6, 4, 3), where water is very dark.
2. Open the label file on top of it, with a paletted style: 1 blue, 0 transparent, −1 grey; opacity 50%.
3. Correct it with the Serval plugin (Plugins → Manage → "Serval"). Choose the label layer and a brush size,
   then paint:
   - **delete** false water: paint 0, for example dark shadows, asphalt or dark wet soil;
   - **add** missed water: paint 1, for example flooded rice under young plants or murky water;
   - **mark NoData**: paint −1 wherever you cannot tell, for example haze, cloud edges or mixed pixels.
4. Save the layer. Keep the file name, the int16 type, the CRS and the 512 × 512 grid.
5. Rerun the scores: `python scripts/eval_indo_labels.py`. It also writes which labels were changed.

Rule of thumb (as in Sen1Floods11): mark water only where you are sure from the optical image. When in
doubt, use NoData, never a guess.

## Review images
- Use only `outputs/indo_labels/review/`: true colour, false colour, radar VH and the label, with no model.
- **Do not open `outputs/indo_labels/review_with_model/` before the labels are corrected.** It shows the E1
  prediction, and seeing it would bias the correction toward the model being scored.

## Procedure (two people per chip)
1. Each person corrects the chip alone, from the 4-panel PNG and the S2 GeoTIFF.
2. The two corrections are compared. Wherever they disagree, the pixels become NoData (−1).
3. Write one line per chip in `corrections.csv`: chip, condition, who, what was changed and why, minutes spent.
4. Then run `python scripts/eval_indo_labels.py`.
"""


if __name__ == "__main__":
    cmd = sys.argv[1] if len(sys.argv) > 1 else "dates"
    if cmd == "dates":
        find_dates(sys.argv[2:] or None)
    else:
        {"chips": pick_chips, "fetch": fetch, "label": labels_and_review, "aux": aux, "label2": labels_v2,
         "label3": labels_v3, "approval": approval_sheet}[cmd]()
