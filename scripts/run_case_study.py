"""Run the Phase 7 case-study pipeline for one configured event: masks, water table, change maps, S1-vs-S2 check.

    python scripts/run_case_study.py --event kalsel_2021
    python scripts/run_case_study.py --event kalsel_2021 --redo      # overwrite existing masks

The same steps as notebooks/04_indonesia_case_study.ipynb (written for Demak), for any
event in configs/indonesia_events.yaml whose scenes are in data/indonesia/<event>/
(e.g. from `python -m src.gee.export_indonesia --event <event> --s2 --jrc --local`).

Writes to outputs/<event>/, with the same names the notebook uses:
    <event>_<phase>_e1_s1_mask.tif (+ _summary.json)     radar water per pass (E1, 3 seeds)
    <event>_<phase>_e2_s2[_clear]_mask.tif                optical water, clouds -> NoData (E2)
    <event>_water_table.csv                               km2 per pass, new vs baseline, rain
    <event>_<change>_change.tif                           change classes per configured pair
    <event>_s1_vs_s2_agreement.csv                        radar vs optical, whole box and land only
"""

from __future__ import annotations

import argparse
import json
import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd
import rasterio

REPO = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO))

from src.case_study import (  # noqa: E402
    acquisitions, agreement, event_tz, load_manifest, load_rainfall, mask_clouds, ndwi_water, rain_before,
    scene_path, water_table,
)
from src.gee.export_indonesia import get_event  # noqa: E402
from src.predict import area_km2, change_classes, load_runs, predict_geotiff, write_mask  # noqa: E402
from src.radar_model import MAIN, files as radar_files, load_radar  # noqa: E402

S1_RUNS = [f"outputs/e1_unet_s1_s{s}" for s in (42, 0, 1)]
S2_RUNS = [f"outputs/e2_unet_s2_s{s}" for s in (42, 0, 1)]
S1_EXPS = ("e1_unet_s1", "e6_segformer_s1", "e7_deeplab_s1", MAIN)   # radar-only models; MAIN = the website's U-Net


def s1_model(exp: str) -> tuple[list[str], str]:
    """(3 seed runs, mask suffix) for a radar model: e1_unet_s1 -> e1_s1, e6_segformer_s1 -> e6_s1."""
    if exp not in S1_EXPS:
        raise ValueError(f"unknown radar model {exp!r}; one of {S1_EXPS}")
    if exp == MAIN:
        return [p.relative_to(REPO).as_posix() for p in radar_files(exp)], "unet"
    return [f"outputs/{exp}_s{s}" for s in (42, 0, 1)], f"{exp.split('_')[0]}_s1"


def default_out(event: str, exp: str) -> Path:
    """E1 writes to outputs/<event>/, E6 and E7 to outputs/<event>_<e6|e7>/, the website's U-Net to
    outputs/web_unet/<event>/, so E1's files stay."""
    if exp == MAIN:
        return REPO / "outputs" / "web_unet" / event
    tag = exp.split("_")[0]
    return REPO / "outputs" / (event if tag == "e1" else f"{event}_{tag}")


def manifest_path(event: str) -> Path:
    for p in (REPO / "docs" / "case_study" / f"{event}_export_manifest.json",
              REPO / "data" / "indonesia" / event / "export_manifest.json"):
        if p.exists():
            return p
    raise FileNotFoundError(f"no export manifest for {event}; run src.gee.export_indonesia first")


def predict_phases(runs, phases, kind, suffix, scenes, out, event, redo=False) -> dict[str, Path]:
    loaded, masks = None, {}
    for ph in phases:
        mask = out / f"{event}_{ph}_{suffix}_mask.tif"
        if mask.exists() and not redo:
            print(f"{ph:9s} reuse {mask.name}")
        else:
            loaded = loaded or (load_radar() if suffix == "unet" else load_runs([REPO / r for r in runs]))
            t0 = time.time()
            kw = {"s1_path": scene_path(scenes, event, ph, "s1")} if kind == "s1" else \
                {"s2_path": scene_path(scenes, event, ph, "s2")}
            s = predict_geotiff(runs, mask, loaded=loaded, threshold=loaded[1].get("threshold", 0.5), **kw) | {"runs": runs}
            (out / f"{event}_{ph}_{suffix}_summary.json").write_text(json.dumps(s, indent=2), encoding="utf-8")
            print(f"{ph:9s} {kind} water {s['water_area_km2']:7.1f} km2 ({time.time() - t0:.0f} s)")
        masks[ph] = mask
    return masks


def read1(path):
    with rasterio.open(path) as src:
        return src.read(1), src.profile


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--event", required=True)
    ap.add_argument("--scenes", type=Path, default=None, help="default data/indonesia/<event>")
    ap.add_argument("--out", type=Path, default=None, help="default outputs/<event>")
    ap.add_argument("--redo", action="store_true")
    ap.add_argument("--s1-exp", default="e1_unet_s1", choices=S1_EXPS, help="radar model (default E1)")
    ap.add_argument("--s2-from", type=Path, default=None,
                    help="folder with this event's E2 masks to reuse (e.g. the E1 output), instead of predicting them again")
    args = ap.parse_args()
    s1_runs, s1_suffix = s1_model(args.s1_exp)

    ev = get_event(args.event)
    name = ev["name"]
    scenes = args.scenes or REPO / "data" / "indonesia" / name
    out = args.out or default_out(name, args.s1_exp)
    out.mkdir(parents=True, exist_ok=True)
    tz = event_tz(ev)
    manifest = load_manifest(manifest_path(name))
    s1_dates, s2_dates = acquisitions(manifest, "s1", tz), acquisitions(manifest, "s2", tz)
    s1_phases = [p for p in ev["windows"] if scene_path(scenes, name, p, "s1").exists()]
    s2_phases = [p for p in ev["windows"] if scene_path(scenes, name, p, "s2").exists()
                 and scene_path(scenes, name, p, "s2cloud").exists()]
    missing = [p for p in ev["windows"] if p not in s1_phases]
    if missing:
        print("no S1 scene (skipped):", ", ".join(missing))
    base = ev.get("baseline", "before")
    if base not in s1_phases:
        raise SystemExit(f"the baseline phase {base!r} has no S1 scene in {scenes}")

    s1_masks = predict_phases(s1_runs, s1_phases, "s1", s1_suffix, scenes, out, name, args.redo)
    s2_masks = {}
    if s2_phases and args.s2_from and all((args.s2_from / f"{name}_{ph}_e2_s2_clear_mask.tif").exists() for ph in s2_phases):
        s2_masks = {ph: args.s2_from / f"{name}_{ph}_e2_s2_clear_mask.tif" for ph in s2_phases}
        print("reuse E2 masks from", args.s2_from)
    elif s2_phases:
        raw = predict_phases(S2_RUNS, s2_phases, "s2", "e2_s2", scenes, out, name, args.redo)
        for ph in s2_phases:
            m, prof = read1(raw[ph])
            cloud, _ = read1(scene_path(scenes, name, ph, "s2cloud"))
            s2_masks[ph] = write_mask(out / f"{name}_{ph}_e2_s2_clear_mask.tif", mask_clouds(m, cloud), prof)

    jrc = scene_path(scenes, name, None, "jrc")
    perm, prof = read1(jrc) if jrc.exists() else (None, read1(s1_masks[base])[1])
    T, CRS = prof["transform"], prof["crs"]
    masks = {ph: read1(p)[0] for ph, p in s1_masks.items()}

    rain_csv = REPO / "docs" / "case_study" / f"{name}_rainfall.csv"
    rain = load_rainfall(rain_csv) if rain_csv.exists() else None
    table = water_table(masks, T, CRS, perm, s1_dates)
    table["local_time"] = [s1_dates[p].strftime(f"%d %b %H:%M {tz.tzname(None)}") for p in table["phase"]]
    table["new_vs_before_km2"] = [area_km2(change_classes(masks[base], masks[p], perm) == 2, T, CRS)
                                  for p in table["phase"]]
    if rain is not None:
        table["rain_7d_mm"] = [rain_before(rain, s1_dates[p]) for p in table["phase"]]
    table.to_csv(out / f"{name}_water_table.csv", index=False)
    print(table.round(1).to_string(index=False))

    for cname, (a, b) in (ev.get("changes") or {}).items():
        if a in masks and b in masks:
            ch = change_classes(masks[a], masks[b], perm)
            write_mask(out / f"{name}_{cname}_change.tif", ch, prof)
            print(f"{cname}: {area_km2(ch == 2, T, CRS):.1f} km2 new flood water ({a} -> {b})")

    rows = []
    for ph in s2_phases:
        # nearest radar pass to the optical date
        s1p = min(s1_phases, key=lambda p: abs((s1_dates[p] - s2_dates[ph]).total_seconds()))
        cloud, _ = read1(scene_path(scenes, name, ph, "s2cloud"))
        with rasterio.open(scene_path(scenes, name, ph, "s2")) as src:
            ndwi = ndwi_water(src.read(), cloud)
        s1m = mask_clouds(masks[s1p], cloud)
        s2m = read1(s2_masks[ph])[0]
        for ref_name, ref in (("S2 model (E2)", s2m), ("NDWI > 0", ndwi)):
            for scope in ("whole box", "land only"):
                p_, r_ = s1m, ref
                if scope == "land only" and perm is not None:
                    p_, r_ = np.where(perm == 1, 255, s1m), np.where(perm == 1, 255, ref)
                a = agreement(p_, r_)
                rows.append({"optical date": s2_dates[ph].date(), "radar date": s1_dates[s1p].date(), "reference": ref_name,
                             "scope": scope, **{k: a[k] for k in ("iou", "precision", "recall", "valid_frac")},
                             "radar_water_frac": float(((p_ == 1) & (p_ != 255) & (r_ != 255)).sum() / max(1, ((p_ != 255) & (r_ != 255)).sum())),
                             "ref_water_frac": float(((r_ == 1) & (p_ != 255) & (r_ != 255)).sum() / max(1, ((p_ != 255) & (r_ != 255)).sum()))})
    if rows:
        agree = pd.DataFrame(rows)
        agree.to_csv(out / f"{name}_s1_vs_s2_agreement.csv", index=False)
        print(agree.round(3).to_string(index=False))
    else:
        print("no optical scene under the cloud limit: no S1-vs-S2 check")
    print("wrote", out)


if __name__ == "__main__":
    main()
