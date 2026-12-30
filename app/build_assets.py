"""Pre-render the website's static data: results tables, test-chip index, Demak map layers.

    python -m app.build_assets          # -> app/static/assets/  (+ app/samples/)

Reads what the earlier phases left on disk (outputs/results.csv, the runs' per-chip
CSVs, data/work, outputs/demak_2024, data/indonesia/demak_2024) and writes small
JSON + PNG files, so the site's showcase pages need no model and no large rasters.
Inputs that are missing are skipped with a note, never faked.
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np
import pandas as pd
import rasterio
from rasterio.windows import Window, from_bounds

from app.render import RISK_RAMP, change_map, jpeg_bytes, png_bytes, prob_map, sar_grey, thin, water_map
from src.case_study import cloud_mask, load_manifest
from src.data.io import load_split, read_label
from src.predict import CHANGE_CLASSES, MASK_NODATA, area_km2
from src.viz.maps import read_sar_db
from src.viz.plots import s2_rgb

REPO = Path(__file__).resolve().parents[1]
ASSETS = REPO / "app" / "static" / "assets"
SAMPLES = REPO / "app" / "samples"

# Earlier experiments, shown as results only (30 test chips); seeds are ensembled.
EXPERIMENTS = {
    "e1_unet_s1": {"label": "E1 U-Net · S1 (radar)", "arch": "U-Net (ResNet-34)", "inputs": "s1"},
    "e2_unet_s2": {"label": "E2 U-Net · S2 (optical)", "arch": "U-Net (ResNet-34)", "inputs": "s2"},
    "e3_unet_s1s2": {"label": "E3 U-Net · S1+S2", "arch": "U-Net (ResNet-34)", "inputs": "s1s2"},
    "e4_deeplab": {"label": "E4 DeepLabV3+ · S1+S2", "arch": "DeepLabV3+ (ResNet-34)", "inputs": "s1s2"},
    "e5_segformer": {"label": "E5 SegFormer-B0 · S1+S2", "arch": "SegFormer-B0", "inputs": "s1s2"},
    "e6_segformer_s1": {"label": "E6 SegFormer-B0 · S1 (radar only)", "arch": "SegFormer-B0", "inputs": "s1"},
    "e7_deeplab_s1": {"label": "E7 DeepLabV3+ · S1 (radar only)", "arch": "DeepLabV3+ (ResNet-34)", "inputs": "s1"},
}
# The models a visitor can run (src/radar_model.py): radar only. The first one makes every flood map and km2.
LIVE = {
    "unet_radar": {"label": "New U-Net", "arch": "U-Net (ResNet-50)", "inputs": "s1"},
    "segformer_radar": {"label": "New SegFormer", "arch": "SegFormer (MiT-B2)", "inputs": "s1"},
}
SCORES = REPO / "configs" / "radar_model_scores.json"
SEEDS = (42, 0, 1)
BASELINES = {
    "baseline_otsu_vh_global_med9": "Otsu on VH + 9×9 median",
    "baseline_otsu_provided": "Otsu (dataset-provided)",
    "baseline_otsu_vh_global": "Otsu on VH (global)",
    "baseline_otsu_vh_chip": "Otsu on VH (per chip)",
}

EVENT = "demak_2024"     # the main case study (upload sample, susceptibility CV)
EVENTS = ["demak_2024", "kalsel_2021", "kalteng_2021", "kalbar_2021"]   # case studies shown on the site, in order; missing ones are skipped
LAYER_PX = 1250          # event layers are thinned to this many px per side (display only)
SAMPLE_BOUNDS = (110.73, -6.93, 110.83, -6.83)   # lon/lat box around the Wulan meander for the upload sample


def run_dirs(exp: str) -> list[Path]:
    return [REPO / "outputs" / f"{exp}_s{s}" for s in SEEDS]


def _write_json(path: Path, obj) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(obj, indent=1, default=float), encoding="utf-8")


def _write_png(path: Path, rgb) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_bytes(png_bytes(rgb))


def _write_jpg(path: Path, rgb) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_bytes(jpeg_bytes(rgb))


def _f(x):
    return None if x is None or (isinstance(x, float) and np.isnan(x)) else float(x)


# --------------------------------------------------------------------------- results


def build_results(results_csv: Path) -> dict:
    df = pd.read_csv(results_csv)
    df = df[df["tier"] == "work"]
    exps = []
    for exp, meta in EXPERIMENTS.items():
        rows = {sp: df[(df["exp"] == exp) & (df["split"] == sp)] for sp in ("valid", "test")}
        t = rows["test"]
        if t.empty:
            continue
        exps.append({
            "id": exp, **meta,
            "test_iou": _f(t["iou"].mean()), "test_iou_std": _f(t["iou"].std()),
            "test_seeds": [{"seed": int(s), "iou": _f(i)} for s, i in zip(t["seed"], t["iou"])],
            "valid_iou": _f(rows["valid"]["iou"].mean()),
            "precision": _f(t["precision"].mean()), "recall": _f(t["recall"].mean()),
        })
    base = []
    for exp, label in BASELINES.items():
        t = df[(df["exp"] == exp) & (df["split"] == "test")]
        if not t.empty:
            base.append({"id": exp, "label": label, "test_iou": _f(t["iou"].iloc[0])})
    return {"experiments": exps, "baselines": base, "live": [{"id": k, **v} for k, v in LIVE.items()],
            "scores": json.loads(SCORES.read_text(encoding="utf-8"))}


def build_chips(data_root: Path) -> list[dict]:
    """Test chips with label stats and each experiment's mean test IoU on that chip."""
    per_chip = {}
    for exp in EXPERIMENTS:
        frames = [pd.read_csv(d / "per_chip_test.csv") for d in run_dirs(exp) if (d / "per_chip_test.csv").exists()]
        if frames:
            per_chip[exp] = pd.concat(frames).groupby("chip_id")["iou"].mean()
    chips = []
    for rec in load_split(data_root, "test"):
        lab = read_label(rec.label)
        chips.append({
            "id": rec.chip_id, "country": rec.country, "has_s2": rec.has_s2,
            "water_frac": float((lab == 1).mean()), "nodata_frac": float((lab < 0).mean()),
            "iou": {exp: _f(s.get(rec.chip_id)) for exp, s in per_chip.items()},
        })
    return chips


# --------------------------------------------------------------------------- case studies


def _read_mask(path: Path):
    with rasterio.open(path) as src:
        return src.read(1), src.transform, src.crs


def _iso(d):
    return d.isoformat() if hasattr(d, "isoformat") else str(d)


def build_event(name: str, out_dir: Path, scenes: Path, case_dir: Path, assets: Path,
                suffix: str = "unet") -> dict | None:
    """One case study's JSON + map layers (assets/<event>/), from its config and pipeline outputs."""
    from src.gee.export_indonesia import get_event

    ev = get_event(name)
    table_csv = out_dir / f"{name}_water_table.csv"
    if not table_csv.exists():
        return None
    lay = assets / name
    rel = f"assets/{name}"
    mpath = case_dir / f"{name}_export_manifest.json"
    if not mpath.exists():
        mpath = scenes / "export_manifest.json"
    manifest = load_manifest(mpath)
    table = pd.read_csv(table_csv).rename(columns={"new_vs_28jan_km2": "new_vs_before_km2"})
    agree_csv = out_dir / f"{name}_s1_vs_s2_agreement.csv"
    agree = pd.read_csv(agree_csv) if agree_csv.exists() else pd.DataFrame()
    if "scope" not in agree.columns and len(agree):
        agree["scope"] = "whole box"
    rain_csv = case_dir / f"{name}_rainfall.csv"
    rain = pd.read_csv(rain_csv) if rain_csv.exists() else pd.DataFrame(columns=["date", "rain_mm"])
    phases = list(ev["windows"])
    labels = {p: ev.get("phase_labels", {}).get(p, p.capitalize()) for p in phases}

    perm = None
    jrc_path = scenes / f"{name}_jrc.tif"
    if jrc_path.exists():
        perm, _, _ = _read_mask(jrc_path)
    layers, missing = [], []
    for ph in phases:
        m_path = out_dir / f"{name}_{ph}_{suffix}_mask.tif"
        if m_path.exists():
            m, _, _ = _read_mask(m_path)
            _write_png(lay / f"water_{ph}.png", thin(water_map(m, perm), LAYER_PX))
            layers.append({"id": f"water_{ph}", "phase": ph, "kind": "water", "file": f"{rel}/water_{ph}.png"})
        else:
            missing.append(m_path.name)
        s1 = scenes / f"{name}_{ph}_s1.tif"
        if s1.exists():
            vh, _ = read_sar_db(s1, "VH")
            _write_jpg(lay / f"sar_{ph}.jpg", sar_grey(thin(vh, LAYER_PX)))
            layers.append({"id": f"sar_{ph}", "phase": ph, "kind": "sar", "file": f"{rel}/sar_{ph}.jpg"})
        else:
            missing.append(s1.name)
        s2 = scenes / f"{name}_{ph}_s2.tif"
        if s2.exists():
            with rasterio.open(s2) as src:
                k = max(1, int(np.ceil(max(src.shape) / LAYER_PX)))
                arr = src.read()[:, ::k, ::k]
            cl_path = scenes / f"{name}_{ph}_s2cloud.tif"
            excl = None
            if cl_path.exists():
                with rasterio.open(cl_path) as src:
                    excl = cloud_mask(src.read(1)[::k, ::k])
            _write_jpg(lay / f"rgb_{ph}.jpg", s2_rgb(arr, exclude=excl))
            layers.append({"id": f"rgb_{ph}", "phase": ph, "kind": "optical", "file": f"{rel}/rgb_{ph}.jpg"})

    changes = []
    for cname, (a, b) in (ev.get("changes") or {}).items():
        p = out_dir / f"{name}_{cname}_change.tif"
        if not p.exists():
            missing.append(p.name)
            continue
        c, transform, crs = _read_mask(p)
        _write_png(lay / f"change_{cname}.png", thin(change_map(c), LAYER_PX))
        changes.append({"id": f"change_{cname}", "wave": cname, "from": a, "to": b, "file": f"{rel}/change_{cname}.png",
                        "note": (ev.get("notes") or {}).get(cname),
                        "areas_km2": {CHANGE_CLASSES[k]: area_km2(c == k, transform, crs) for k in (1, 2, 3)},
                        "nodata_km2": area_km2(c == MASK_NODATA, transform, crs)})

    s1_times = {i["phase"]: i["acq_time"] for i in manifest["images"] if i["kind"] == "s1"}
    optical = sorted(({"phase": i["phase"], "acq_time": i["acq_time"], "cloud_frac": _f(i.get("aoi_cloud_frac"))}
                      for i in manifest["images"] if i["kind"] == "s2"), key=lambda o: o["acq_time"])
    rows = [{k: (None if isinstance(v, float) and np.isnan(v) else v) for k, v in r.items()}
            | {"label": labels.get(r["phase"], r["phase"]), "acq_time_utc": s1_times.get(r["phase"])}
            for r in table.to_dict("records")]
    tz = ev.get("timezone") or {"name": "WIB", "utc_offset": 7}
    return {
        "event": name, "title": ev.get("title", name), "short": ev.get("short", name),
        "summary": " ".join(str(ev.get("summary", "")).split()),
        "description": " ".join(str(ev.get("description", "")).split()), "verified": bool(ev.get("verified")),
        "hard_case": bool(ev.get("hard_case")),
        "bbox": list(ev["bbox"]), "timezone": tz, "baseline": ev.get("baseline", "before"),
        "markers": [{"label": m["label"], "date": _iso(m["date"])} for m in ev.get("markers") or []],
        "phases": phases, "phase_labels": labels, "notes": ev.get("notes") or {},
        "water_table": rows, "rainfall": rain.to_dict("records"),
        "agreement": json.loads(agree.to_json(orient="records", date_format="iso")) if len(agree) else [],
        "optical": optical, "layers": layers, "changes": changes, "missing_inputs": missing,
        **({"map_presets": ev["map_presets"]} if ev.get("map_presets") else {}),
        **({"map_presets_note": " ".join(str(ev["map_presets_note"]).split())} if ev.get("map_presets_note") else {}),
    }


def _rank_scale(prob: np.ndarray) -> np.ndarray:
    """Probabilities -> percentile rank in [0, 1] (NaN kept), so the colour ramp shows relative risk."""
    out = np.full(prob.shape, np.nan, np.float32)
    ok = np.isfinite(prob)
    r = pd.Series(prob[ok]).rank(pct=True).to_numpy()
    out[ok] = r
    return out


def build_susceptibility(sus_dir: Path, assets: Path, event: str = EVENT) -> dict | None:
    """Susceptibility maps (CNN, logistic regression) as layers + the CV metrics, if the run exists."""
    mpath = sus_dir / "metrics.json"
    if not mpath.exists():
        return None
    metrics = json.loads(mpath.read_text(encoding="utf-8"))
    layers = []
    for kind, label in (("cnn", "Susceptibility · CNN"), ("logreg", "Susceptibility · logistic regression")):
        tif = sus_dir / f"{event}_susceptibility_{kind}.tif"
        if not tif.exists():
            continue
        with rasterio.open(tif) as src:
            prob = src.read(1)
        _write_png(assets / event / f"susceptibility_{kind}.png", prob_map(_rank_scale(prob), ramp_hex=RISK_RAMP))
        layers.append({"id": f"susceptibility_{kind}", "kind": "susceptibility", "model": kind, "text": label,
                       "file": f"assets/{event}/susceptibility_{kind}.png"})
    coef = sus_dir / "logreg_coefficients.csv"
    return {"layers": layers, "results": metrics["results"], "cv": metrics.get("cv"),
            "label_counts": metrics.get("label_counts"), "quick": metrics.get("cv", {}).get("epochs", 99) < 5,
            "coefficients": pd.read_csv(coef).to_dict("records") if coef.exists() else []}


def build_transfer(tr_dir: Path, assets: Path, event: str) -> dict | None:
    """Demak-trained susceptibility scored on another event (src.susceptibility --transfer-to)."""
    mpath = tr_dir / "transfer_metrics.json"
    if not mpath.exists():
        return None
    metrics = json.loads(mpath.read_text(encoding="utf-8"))
    layers = []
    for kind, label in (("cnn", "Risk predicted from Demak · CNN"), ("logreg", "Risk predicted from Demak · logistic regression")):
        tif = tr_dir / f"{event}_susceptibility_{kind}.tif"
        if tif.exists():
            with rasterio.open(tif) as src:
                prob = src.read(1)
            _write_png(assets / event / f"susceptibility_{kind}.png", prob_map(_rank_scale(prob), ramp_hex=RISK_RAMP))
            layers.append({"id": f"susceptibility_{kind}", "kind": "susceptibility", "model": kind, "text": label,
                           "file": f"assets/{event}/susceptibility_{kind}.png"})
    return {"layers": layers, **{k: metrics[k] for k in ("train_event", "train_wave", "test_event", "results",
                                                       "label_counts", "seeds_cnn")}}


def build_sample(scenes: Path, dest: Path) -> Path | None:
    """A ~1,100 px crop of the 9 Feb radar scene, as a ready-made upload for the live demo."""
    src_path = scenes / f"{EVENT}_during_s1.tif"
    if not src_path.exists():
        return None
    with rasterio.open(src_path) as src:
        win = from_bounds(*SAMPLE_BOUNDS, transform=src.transform).round_offsets().round_lengths()
        win = win.intersection(Window(0, 0, src.width, src.height))
        arr = src.read(window=win)
        prof = src.profile.copy()
        prof.update(width=win.width, height=win.height, transform=src.window_transform(win), compress="deflate")
    dest.parent.mkdir(parents=True, exist_ok=True)
    with rasterio.open(dest, "w", **prof) as dst:
        dst.write(arr)
    return dest


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--results", default=REPO / "outputs" / "results.csv", type=Path)
    ap.add_argument("--data-root", default=REPO / "data" / "work", type=Path)
    ap.add_argument("--demak-out", default=REPO / "outputs" / "web_unet" / "demak_2024", type=Path)
    ap.add_argument("--scenes", default=REPO / "data" / "indonesia" / EVENT, type=Path)
    ap.add_argument("--case-dir", default=REPO / "docs" / "case_study", type=Path)
    ap.add_argument("--susceptibility", default=REPO / "outputs" / "demak_2024" / "susceptibility", type=Path)
    ap.add_argument("--sample-only", action="store_true",
                    help="only (re)build the upload sample in app/samples/; app/static/assets/ is left untouched")
    args = ap.parse_args()
    if args.sample_only:
        sample = build_sample(args.scenes, SAMPLES / "demak_2024_09feb_s1_crop.tif")
        print("upload sample:", sample or f"skipped (no {EVENT}_during_s1.tif in {args.scenes})")
        return

    _write_json(ASSETS / "results.json", build_results(args.results))
    chips = build_chips(args.data_root)
    _write_json(ASSETS / "chips.json", chips)
    events = []
    for name in EVENTS:
        out_dir = args.demak_out if name == EVENT else REPO / "outputs" / "web_unet" / name
        scenes = args.scenes if name == EVENT else REPO / "data" / "indonesia" / name
        ev = build_event(name, out_dir, scenes, args.case_dir, ASSETS)
        if ev is None:
            print(f"{name}: no case-study outputs yet (scripts/run_case_study.py --event {name}); skipped")
            continue
        if name == EVENT:
            ev["susceptibility"] = build_susceptibility(args.susceptibility, ASSETS, name)
        else:
            ev["transfer"] = build_transfer(REPO / "outputs" / name / "susceptibility_transfer", ASSETS, name)
        _write_json(ASSETS / f"{name}.json", ev)
        events.append({"event": name, "short": ev["short"], "title": ev["title"]})
        sus = ev.get("susceptibility") or ev.get("transfer")
        print(f"{name}: {len(ev['layers'])} layers, {len(ev['changes'])} change maps, "
              f"susceptibility {'yes' if sus else 'no'}" + (" (QUICK run)" if sus and sus.get("quick") else ""))
        if ev["missing_inputs"]:
            print("  skipped (not on this machine):", ", ".join(ev["missing_inputs"]))
    _write_json(ASSETS / "events.json", events)
    sample = build_sample(args.scenes, SAMPLES / "demak_2024_09feb_s1_crop.tif")
    print(f"results.json, chips.json ({len(chips)} test chips), events.json ({len(events)} case studies)")
    print("upload sample:", sample or "skipped (no during S1 scene)")


if __name__ == "__main__":
    main()
