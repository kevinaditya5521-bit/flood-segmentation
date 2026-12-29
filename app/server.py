"""Local website for presenting the project: results showcase + live flood mapping.

    python -m app.server                  # http://127.0.0.1:8000
    python -m app.server --port 8080 --device cpu

Static pages come from app/static (build their data with `python -m app.build_assets`).
The /api routes run the trained seed ensembles from outputs/<exp>_s<seed>/ on the GPU if
there is one. Everything is local: no CDN, no external requests, so it works offline.
"""

from __future__ import annotations

import argparse
import json
import tempfile
import threading
import time
import uuid
from collections import OrderedDict
from functools import lru_cache
from pathlib import Path

import numpy as np
import rasterio
import torch
from fastapi import FastAPI, File, Form, HTTPException, UploadFile
from fastapi.responses import FileResponse, Response
from fastapi.staticfiles import StaticFiles
from pydantic import BaseModel

from app.build_assets import ASSETS, EXPERIMENTS, REPO, SAMPLES, run_dirs
from app.render import data_url, error_map, label_map, prob_map, sar_grey, thin, water_map, water_overlay
from src.data.io import S1_BANDS, S2_BANDS, load_split, read_label
from src.predict import MASK_NODATA, _read_s1, area_km2, load_inputs, load_runs, predict_array, write_mask
from src.utils.device import amp_enabled
from src.viz.plots import s2_rgb

STATIC = REPO / "app" / "static"
DATA_ROOT = REPO / "data" / "work"
UNSEEN_ROOT = REPO / "data" / "unseen"     # Phase 12: Bolivia + leftover chips never seen by the models
MAX_UPLOAD_PX = 6000          # longest side of an uploaded raster
MAX_UPLOAD_MB = 400
DISPLAY_PX = 1400             # uploaded results are thinned to this for the browser
THRESHOLD = 0.5

app = FastAPI(title="FloodLens: flood mapping with Sentinel-1/2", docs_url="/api/docs", redoc_url=None)
_state = {"device": None}
_model_lock = threading.Lock()
_downloads: OrderedDict[str, tuple[bytes, str]] = OrderedDict()   # token -> (GeoTIFF bytes, filename)
_loaded: set[str] = set()   # experiments whose models are in memory


def device() -> torch.device:
    if _state["device"] is None:
        _state["device"] = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    return _state["device"]


# --------------------------------------------------------------------------- models and chips


@lru_cache(maxsize=None)
def get_models(exp: str):
    """(models, cfg, device) for an experiment's seed ensemble; loaded once, then cached."""
    if exp not in EXPERIMENTS:
        raise HTTPException(404, f"unknown experiment {exp!r}")
    dirs = [d for d in run_dirs(exp) if (d / "best.pt").exists()]
    if not dirs:
        raise HTTPException(503, f"no trained runs for {exp} under outputs/ on this machine")
    return load_runs(dirs, device())


@lru_cache(maxsize=1)
def test_chips() -> dict:
    return {r.chip_id: r for r in load_split(DATA_ROOT, "test")}


@lru_cache(maxsize=1)
def unseen_chips() -> dict:
    """Chips listed in data/unseen/manifest.json (scripts/phase12_unseen.py); empty if they were not fetched."""
    from src.data.io import ChipRecord, country_from_chip_id
    man = UNSEEN_ROOT / "manifest.json"
    if not man.exists():
        return {}
    ids = json.loads(man.read_text(encoding="utf-8"))
    out = {}
    for cid in ids.get("bolivia", []) + ids.get("leftover", []):
        s1, lab, s2 = (UNSEEN_ROOT / k / f"{cid}_{k}.tif" for k in ("S1Hand", "LabelHand", "S2Hand"))
        if s1.exists() and lab.exists():
            out[cid] = ChipRecord(chip_id=cid, country=country_from_chip_id(cid), s1=s1, label=lab, s2=s2 if s2.exists() else None)
    return out


def get_chip(chip_id: str):
    chip = test_chips().get(chip_id) or unseen_chips().get(chip_id)   # fixed lists: ids never become paths directly
    if chip is None:
        raise HTTPException(404, f"unknown test chip {chip_id!r}")
    return chip


def _run(exp: str, s1=None, s2=None):
    models, cfg, dev = get_models(exp)
    image, invalid, profile = load_inputs(cfg, s1, s2)
    t0 = time.perf_counter()
    with _model_lock:   # one GPU job at a time
        prob = predict_array(models, image, dev, batch_size=4, use_amp=amp_enabled(dev, cfg["train"].get("amp", "auto")))
        if dev.type == "cuda":
            torch.cuda.synchronize()
    ms = (time.perf_counter() - t0) * 1000
    mask = (prob > THRESHOLD).astype(np.uint8)
    mask[invalid] = MASK_NODATA
    return prob, mask, invalid, profile, ms, len(models)


def _scores(mask: np.ndarray, label: np.ndarray) -> dict:
    valid = (label >= 0) & (mask != MASK_NODATA)
    p, t = (mask == 1) & valid, (label == 1) & valid
    tp, fp, fn = int((p & t).sum()), int((p & ~t).sum()), int((~p & t).sum())
    tn = int((~p & ~t & valid).sum())

    def r(a, b):
        return a / b if b else None

    return {"iou": r(tp, tp + fp + fn), "precision": r(tp, tp + fp), "recall": r(tp, tp + fn),
            "tp": tp, "fp": fp, "fn": fn, "tn": tn, "false_water_frac": r(fp, fp + tn)}


# --------------------------------------------------------------------------- API


@app.get("/api/status")
def status():
    dev = device()
    avail = {e: all((d / "best.pt").exists() for d in run_dirs(e)) for e in EXPERIMENTS}
    return {"device": str(dev), "gpu": torch.cuda.get_device_name(0) if dev.type == "cuda" else None,
            "experiments": avail, "loaded": sorted(_loaded), "assets_built": (ASSETS / "results.json").exists()}


@app.post("/api/warmup/{exp}")
def warmup(exp: str):
    t0 = time.perf_counter()
    models, _, _ = get_models(exp)
    _loaded.add(exp)
    return {"exp": exp, "n_models": len(models), "load_ms": (time.perf_counter() - t0) * 1000}


@lru_cache(maxsize=64)
def _chip_images(chip_id: str) -> dict:
    chip = get_chip(chip_id)
    s1, _ = _read_s1(chip.s1)
    out = {"vh": data_url(sar_grey(s1[S1_BANDS.index("VH")])), "vv": data_url(sar_grey(s1[S1_BANDS.index("VV")])),
           "label": data_url(label_map(read_label(chip.label))), "rgb": None}
    if chip.s2 is not None:
        with rasterio.open(chip.s2) as src:
            out["rgb"] = data_url(s2_rgb(src.read()))
    return out


@app.get("/api/chips/{chip_id}")
def chip_images(chip_id: str):
    chip = get_chip(chip_id)
    return {"id": chip.chip_id, "country": chip.country, "has_s2": chip.has_s2, **_chip_images(chip_id)}


@lru_cache(maxsize=64)
def _thumb(chip_id: str) -> bytes:
    from app.render import png_bytes
    chip = get_chip(chip_id)
    if chip.s2 is not None:
        with rasterio.open(chip.s2) as src:
            rgb = s2_rgb(src.read()[:, ::4, ::4])
    else:
        s1, _ = _read_s1(chip.s1)
        rgb = sar_grey(s1[S1_BANDS.index("VH"), ::4, ::4])
    return png_bytes(rgb)


@app.get("/api/chips/{chip_id}/thumb.png")
def chip_thumb(chip_id: str):
    return Response(_thumb(chip_id), media_type="image/png", headers={"Cache-Control": "max-age=3600"})


class ChipRequest(BaseModel):
    chip_id: str
    exp: str = "e1_unet_s1"


@app.post("/api/predict/chip")
def predict_chip(req: ChipRequest):
    chip = get_chip(req.chip_id)
    models, cfg, _ = get_models(req.exp)
    _loaded.add(req.exp)
    needs_s2 = cfg["data"]["inputs"] in ("s2", "s1s2")
    if needs_s2 and chip.s2 is None:
        raise HTTPException(400, f"{chip.chip_id} has no Sentinel-2 image; pick an S1-only model")
    prob, mask, invalid, profile, ms, n = _run(req.exp, chip.s1, chip.s2 if needs_s2 else None)
    label = read_label(chip.label)
    s1, _ = _read_s1(chip.s1)
    return {
        "chip_id": chip.chip_id, "exp": req.exp, "n_models": n, "runtime_ms": ms, "device": str(device()),
        "scores": _scores(mask, label),
        "water_km2": area_km2(mask == 1, profile["transform"], profile["crs"]),
        "label_water_km2": area_km2(label == 1, profile["transform"], profile["crs"]),
        "images": {
            "prob": data_url(prob_map(prob, invalid)),
            "overlay": data_url(water_overlay(sar_grey(s1[S1_BANDS.index("VH")]), mask)),
            "errors": data_url(error_map(np.where(mask == MASK_NODATA, 0, mask), label)),
        },
    }


@app.post("/api/predict/upload")
async def predict_upload(file: UploadFile = File(...), exp: str = Form("auto")):
    """Predict on an uploaded GeoTIFF: 2 bands = S1 (VV, VH in dB), 13 bands = S2 L1C."""
    if not (file.filename or "").lower().endswith((".tif", ".tiff")):
        raise HTTPException(400, "upload a GeoTIFF (.tif)")
    with tempfile.TemporaryDirectory() as tmp:
        path = Path(tmp) / "input.tif"
        size = 0
        with open(path, "wb") as f:
            while chunk := await file.read(1 << 20):
                size += len(chunk)
                if size > MAX_UPLOAD_MB * 1e6:
                    raise HTTPException(413, f"file is over {MAX_UPLOAD_MB} MB")
                f.write(chunk)
        try:
            with rasterio.open(path) as src:
                count, shape, crs = src.count, src.shape, src.crs
        except rasterio.errors.RasterioIOError as e:
            raise HTTPException(400, f"not a readable GeoTIFF: {e}") from None
        if max(shape) > MAX_UPLOAD_PX:
            raise HTTPException(413, f"raster is {shape[1]}×{shape[0]} px; the limit is {MAX_UPLOAD_PX} px per side")
        if count == len(S1_BANDS):
            kind, s1, s2 = "s1", path, None
        elif count == len(S2_BANDS):
            kind, s1, s2 = "s2", None, path
        else:
            raise HTTPException(400, f"expected 2 bands (S1 VV, VH in dB) or 13 bands (S2), got {count}")
        if exp == "auto":
            exp = "e1_unet_s1" if kind == "s1" else "e2_unet_s2"
        if EXPERIMENTS.get(exp, {}).get("inputs") != kind:
            raise HTTPException(400, f"{exp} does not take {kind.upper()}-only input; use "
                                     f"{'e1_unet_s1' if kind == 's1' else 'e2_unet_s2'}")
        _loaded.add(exp)
        prob, mask, invalid, profile, ms, n = _run(exp, s1, s2)
        if kind == "s1":
            raw, _ = _read_s1(path)
            backdrop = sar_grey(thin(raw[S1_BANDS.index("VH")], DISPLAY_PX))
        else:
            with rasterio.open(path) as src:
                k = max(1, int(np.ceil(max(shape) / DISPLAY_PX)))
                backdrop = (s2_rgb(src.read()[:, ::k, ::k]) * 255).astype(np.uint8)
        out_tif = Path(tmp) / "mask.tif"
        write_mask(out_tif, mask, profile)
        token = uuid.uuid4().hex
        _downloads[token] = (out_tif.read_bytes(), f"{Path(file.filename).stem}_{exp}_water.tif")
        while len(_downloads) > 10:
            _downloads.popitem(last=False)
    transform = profile["transform"]
    geo = crs is not None
    return {
        "filename": file.filename, "kind": kind, "exp": exp, "n_models": n, "runtime_ms": ms,
        "device": str(device()), "shape": list(shape), "crs": str(crs) if geo else None,
        "water_km2": area_km2(mask == 1, transform, crs) if geo else None,
        "valid_km2": area_km2(mask != MASK_NODATA, transform, crs) if geo else None,
        "water_frac": float((mask == 1).sum() / max(1, (mask != MASK_NODATA).sum())),
        "nodata_frac": float(invalid.mean()),
        "images": {"backdrop": data_url(backdrop), "overlay": data_url(water_overlay(backdrop, thin(mask, DISPLAY_PX))),
                   "mask": data_url(water_map(thin(mask, DISPLAY_PX))), "prob": data_url(prob_map(thin(prob, DISPLAY_PX)))},
        "download": f"/api/download/{token}",
    }


@app.get("/api/download/{token}")
def download(token: str):
    if token not in _downloads:
        raise HTTPException(404, "result expired; run the prediction again")
    data, name = _downloads[token]
    return Response(data, media_type="image/tiff", headers={"Content-Disposition": f'attachment; filename="{name}"'})


@app.get("/api/samples/{name}")
def sample(name: str):
    files = {p.name: p for p in SAMPLES.glob("*.tif")}   # only files that are in app/samples
    if name not in files:
        raise HTTPException(404, "no such sample")
    return FileResponse(files[name], media_type="image/tiff", filename=name)


@app.get("/api/samples")
def samples():
    return [{"name": p.name, "mb": p.stat().st_size / 1e6} for p in sorted(SAMPLES.glob("*.tif"))]


# --------------------------------------------------------------------------- test a new area (src/region.py)

REGION_CACHE_VERSION = 4   # bump when the response format or the pipeline changes


@lru_cache(maxsize=4)
def susceptibility_bundle(model_dir: str | None = None):
    """The saved susceptibility model: the main model, or (model_dir) a region's history model."""
    from src.susceptibility import MODEL_DIR, load_saved_model

    try:
        return load_saved_model(Path(model_dir) if model_dir else MODEL_DIR, device())
    except FileNotFoundError as e:
        raise HTTPException(503, str(e)) from None


def _region_cache_key(name: str) -> str:
    import hashlib

    from src import region as rg
    from src.susceptibility import MODEL_DIR

    parts = [str(REGION_CACHE_VERSION), json.dumps(rg.get_region(name, rg.REGIONS_ROOT), sort_keys=True)]
    meta = MODEL_DIR / "model.json"
    parts.append(meta.read_text(encoding="utf-8") if meta.exists() else "")
    h = rg.history_model(rg.get_region(name, rg.REGIONS_ROOT))
    if h:
        hm = Path(h["dir"]) / "model.json"
        parts.append(hm.read_text(encoding="utf-8") if hm.exists() else "missing history model")
    from src.susceptibility import ENSEMBLE_CNN_WEIGHT, MAIN_MAP
    parts.append(f"{rg.HAND_MAX_M}|{rg.JRC_OCCURRENCE_MIN}|{rg.TOP_FRAC}|{rg.OPEN_WATER_SHARE}|{ENSEMBLE_CNN_WEIGHT}|{MAIN_MAP}")
    return hashlib.sha256("\n".join(parts).encode()).hexdigest()[:16]


def _region_public(meta: dict) -> dict:
    keys = ("name", "title", "short", "bbox", "flood_date", "before_date", "timezone", "source", "verified",
            "verification", "notes", "trained_here", "cautionary", "cautionary_label", "history_model", "main_label",
            "final_test")
    out = {k: meta.get(k) for k in keys}
    if not out["history_model"] and meta.get("main_model") != "demak_w1":
        from src import region as rg
        d = rg.default_model()   # no rule of its own: the combined 8-area model
        if d:
            out["history_model"] = {k: d[k] for k in ("folder", "label", "compare_label", "rule")}
    return out


@app.get("/api/regions")
def regions():
    from src import region as rg

    out = []
    for name, meta in rg.list_regions(rg.REGIONS_ROOT).items():
        if meta.get("hidden"):   # e.g. the combined model's final holdout areas: scored offline, not on the website
            continue
        cache = rg.CACHE_ROOT / name / "web.json"
        cached = False
        if cache.exists():
            try:
                cached = json.loads(cache.read_text(encoding="utf-8")).get("cache_key") == _region_cache_key(name)
            except (OSError, json.JSONDecodeError):
                cached = False
        out.append(_region_public(meta) | {"cached": cached})
    return out


class RegionRequest(BaseModel):
    name: str
    refresh: bool = False


def _region_images(s: dict) -> dict:
    from app.render import flood_map, risk_map
    from src import region as rg

    a = s["arrays"]
    already = a["permanent"] == 1
    if a["before"] is not None:
        already = already | (a["before"] == 1)
    already &= a["water"] == 1
    raw, _ = _read_s1(a["s1_flood"])
    vh = raw[S1_BANDS.index("VH")][:a["flood"].shape[0], :a["flood"].shape[1]]
    imgs = {
        "flood": data_url(flood_map(thin(a["flood"], DISPLAY_PX), thin(already, DISPLAY_PX), thin(a["removed_hand"], DISPLAY_PX))),
        "radar": data_url(sar_grey(thin(vh, DISPLAY_PX))),
    }
    for k in rg.SUS_MODELS:
        imgs[f"risk_{k}"] = data_url(risk_map(thin(a[f"rank_{k}"], DISPLAY_PX), thin(a[f"zone_{k}"], DISPLAY_PX)))
    return imgs


@app.post("/api/region/run")
def region_run(req: RegionRequest):
    """Flood map + susceptibility for a prepared region (data/regions/<name>/); cached per region."""
    from src import region as rg

    try:
        meta = rg.get_region(req.name, rg.REGIONS_ROOT)   # lookup in the list: names never become paths
    except KeyError:
        raise HTTPException(404, f"unknown region {req.name!r}") from None
    name = meta["name"]
    cache = rg.CACHE_ROOT / name / "web.json"
    key = _region_cache_key(name)
    if cache.exists() and not req.refresh:
        t0 = time.perf_counter()
        try:
            out = json.loads(cache.read_text(encoding="utf-8"))
        except (OSError, json.JSONDecodeError):
            out = {}
        if out.get("cache_key") == key:
            out["cached"] = True
            out["cache_ms"] = (time.perf_counter() - t0) * 1000
            return out
    load = {}
    t0 = time.perf_counter()
    loaded = get_models("e1_unet_s1")
    _loaded.add("e1_unet_s1")
    load["load_e1"] = time.perf_counter() - t0
    t0 = time.perf_counter()
    try:
        h = rg.history_model(meta)
    except (ValueError, KeyError) as e:
        raise HTTPException(400, f"bad history_model in region.json: {e}") from None
    bundle = susceptibility_bundle(str(h["dir"])) if h else susceptibility_bundle()
    compare = (susceptibility_bundle(), h["compare_label"]) if h else None
    load["load_susceptibility"] = time.perf_counter() - t0
    try:
        with _model_lock:   # one GPU job at a time
            s = rg.run_region(name, loaded, bundle, rg.CACHE_ROOT / name, rg.REGIONS_ROOT, rg.DATA_ROOT,
                              log=lambda *_: None, compare=compare,
                              model_label=h["label"] if h else meta.get("main_label"))
    except (ValueError, FileNotFoundError) as e:
        raise HTTPException(400, str(e)) from None
    t0 = time.perf_counter()
    images = _region_images(s)
    render_s = time.perf_counter() - t0
    s.pop("arrays")
    s["timings_s"] = load | s["timings_s"] | {"render": render_s}
    s["timings_s"]["total"] = sum(v for k, v in s["timings_s"].items() if k != "total")
    out = s | {"region_meta": _region_public(meta), "images": images, "device": str(device()),
               "download": f"/api/region/{name}/download", "cache_key": key, "cached": False}
    cache.parent.mkdir(parents=True, exist_ok=True)
    cache.write_text(json.dumps(out), encoding="utf-8")
    return out


@app.get("/api/region/{name}/download")
def region_download(name: str):
    """ZIP of the region's result GeoTIFFs + summary.json (after /api/region/run)."""
    import io
    import zipfile

    from src import region as rg

    if name not in rg.list_regions(rg.REGIONS_ROOT):
        raise HTTPException(404, "unknown region")
    d = rg.CACHE_ROOT / name
    summary = d / "summary.json"
    if not summary.exists():
        raise HTTPException(404, "no results yet; run the region first")
    files = json.loads(summary.read_text(encoding="utf-8")).get("files", {})
    buf = io.BytesIO()
    with zipfile.ZipFile(buf, "w", zipfile.ZIP_DEFLATED) as z:
        z.write(summary, "summary.json")
        for fname in files.values():
            p = d / Path(fname).name   # names from our own summary, still kept inside the folder
            if p.exists():
                z.write(p, p.name)
    return Response(buf.getvalue(), media_type="application/zip",
                    headers={"Content-Disposition": f'attachment; filename="{name}_results.zip"'})


# --------------------------------------------------------------------------- test your own area (src/own_area.py)

OWN_CACHE_VERSION = 1
# Ready-made examples (scripts/make_own_area_examples.py -> data/own_area_examples/). Expected scores: Demak
# history Ensemble AUC 0.880 on 16 Mar (docs/findings.md Phase 7e); Brebes 0.854, Ngawi/Madiun 2025 0.913 with the
# combined model (final test).
# Their flood maps are built-in events of the event list (src/events.py BUILTIN).
OWN_EXAMPLES = {
    "demak_history": {"mode": "history", "features": "demak_features_30m.tif", "train_event": "demak_w1",
                      "test_event": "demak_w2_16mar"},
    "brebes_new": {"mode": "new", "features": "brebes_features_30m.tif", "test_event": "brebes_2024_02"},
    "ngawi_new": {"mode": "new", "features": "ngawi_features_30m.tif", "test_event": "ngawi_2025_03"},
}
# 14-feature stacks the user can pick instead of uploading one (the examples' stacks)
OWN_FEATURES = {"demak_features_30m.tif": "Demak (example)", "brebes_features_30m.tif": "Brebes (example)",
                "ngawi_features_30m.tif": "Ngawi/Madiun (example)"}
OWN_DOWNLOADS = ("demak_features_30m.tif", "demak_wave1_change_10m.tif", "demak_16mar_change_10m.tif")
OWN_STAGE_PCT = {   # (start, end) of each stage on the progress bar
    "new": {"validate": (0, 30), "predict": (30, 70), "score": (70, 100)},
    "history": {"validate": (0, 3), "logreg": (3, 10), "cnn seed 0": (10, 40), "cnn seed 1": (40, 65),
                "cnn seed 2": (65, 90), "predict": (90, 94), "score": (94, 100)},
}
_jobs: OrderedDict[str, dict] = OrderedDict()


def _combined_bundle():
    from src import region as rg

    d = rg.default_model()
    if d is None:
        raise HTTPException(503, "the combined 8-area model (outputs/susceptibility_experiments/train_all_regions) "
                                 "is not on this machine")
    return susceptibility_bundle(str(d["dir"]))


def _own_images(res: dict) -> dict:
    from app.render import change_map, risk_map
    from src import region as rg

    a = res["arrays"]
    imgs = {f"risk_{k}": data_url(risk_map(thin(a["ranks"][k], DISPLAY_PX), thin(a["zones"][k], DISPLAY_PX)))
            for k in rg.SUS_MODELS}
    for k, c in a["change"].items():
        imgs[f"change_{k}"] = data_url(change_map(thin(c, DISPLAY_PX)))
    return imgs


def _own_job(job: dict, mode: str, paths: dict, workdir: Path, cache: Path | None):
    import shutil

    from src import own_area as oa

    def progress(stage, done, total):
        lo, hi = OWN_STAGE_PCT[mode].get(stage, (job["pct"], job["pct"]))
        job.update(stage=stage, pct=lo + (hi - lo) * (done / max(total, 1)))

    try:
        job.update(state="waiting", stage="waiting")
        with _model_lock:   # one GPU job at a time
            job.update(state="running", started=time.time())
            res = oa.run(mode, paths["features"], paths.get("train"), paths.get("test"), _combined_bundle(),
                         workdir / "model", device(), progress, log=lambda *_: None)
        s = res["summary"] | {"images": _own_images(res), "device": str(device()), "cached": False}
        if cache is not None:
            cache.parent.mkdir(parents=True, exist_ok=True)
            cache.write_text(json.dumps(s), encoding="utf-8")
        job.update(state="done", pct=100, result=s)
    except oa.InputError as e:
        job.update(state="error", error=str(e), error_code=e.code, error_params=e.params)
    except HTTPException as e:
        job.update(state="error", error=str(e.detail))
    except Exception as e:  # noqa: BLE001  (shown to the user; the server keeps running)
        job.update(state="error", error=f"{type(e).__name__}: {e}")
    finally:
        job["finished"] = time.time()
        shutil.rmtree(workdir, ignore_errors=True)   # uploads and the history model: nothing is kept


async def _save_upload(f: UploadFile, path: Path, max_mb: float, what: str) -> None:
    if not (f.filename or "").lower().endswith((".tif", ".tiff")):
        raise HTTPException(400, f"{what}: upload a GeoTIFF (.tif)")
    size = 0
    with open(path, "wb") as out:
        while chunk := await f.read(1 << 20):
            size += len(chunk)
            if size > max_mb * 1e6:
                raise HTTPException(413, f"{what}: the file is over {max_mb:.0f} MB (the limit)")
            out.write(chunk)


def _example_paths(ex: dict) -> dict:
    """features / train / test paths of a ready-made example (flood maps from the event list)."""
    from src import events as evs
    from src import own_area as oa

    paths = {"features": oa.EXAMPLES / ex["features"]}
    for k in ("train", "test"):
        if ex.get(f"{k}_event"):
            try:
                paths[k] = evs.event_change(ex[f"{k}_event"])
            except KeyError:
                paths[k] = Path(f"missing event {ex[f'{k}_event']}")
    return paths


@lru_cache(maxsize=32)
def _file_sha(path: str, mtime_ns: int) -> str:
    """Content hash, so saved example results stay valid when the files are copied to another computer."""
    import hashlib

    with open(path, "rb") as f:
        return hashlib.file_digest(f, "sha256").hexdigest()[:16]


def _own_cache_key(example: str) -> str:
    import hashlib

    from src import own_area as oa
    from src import region as rg
    from src.susceptibility import ENSEMBLE_CNN_WEIGHT

    ex = OWN_EXAMPLES[example]
    parts = [str(OWN_CACHE_VERSION), json.dumps(ex, sort_keys=True), str(ENSEMBLE_CNN_WEIGHT), str(oa.HISTORY_SEEDS)]
    d = rg.default_model()
    if d and (Path(d["dir"]) / "model.json").exists():
        parts.append((Path(d["dir"]) / "model.json").read_text(encoding="utf-8"))
    for p in _example_paths(ex).values():
        if p.exists():
            parts.append(f"{p.name}:{_file_sha(str(p), p.stat().st_mtime_ns)}")
    return hashlib.sha256("\n".join(parts).encode()).hexdigest()[:16]


@app.get("/api/own/examples")
def own_examples():
    from src import own_area as oa

    from src import events as evs

    out = []
    for name, ex in OWN_EXAMPLES.items():
        ok = all(p.exists() for p in _example_paths(ex).values())
        cache = oa.JOBS / "examples" / f"{name}.json"
        cached = False
        if ok and cache.exists():
            try:
                cached = json.loads(cache.read_text(encoding="utf-8")).get("cache_key") == _own_cache_key(name)
            except (OSError, json.JSONDecodeError):
                cached = False
        out.append({"name": name, "mode": ex["mode"], "available": ok, "cached": cached,
                    "train_event": ex.get("train_event"), "test_event": ex.get("test_event")})
    feats = []
    for f, label in OWN_FEATURES.items():
        p = oa.EXAMPLES / f
        if p.exists():
            with rasterio.open(p) as src:
                feats.append({"name": f, "label": label, "bounds": evs.bounds_of(src.profile),
                              "res_deg": abs(src.transform.a)})
    return {"examples": out, "features": feats, "downloads": [{"name": n, "mb": (oa.EXAMPLES / n).stat().st_size / 1e6}
                                           for n in OWN_DOWNLOADS if (oa.EXAMPLES / n).exists()],
            "limits_mb": {"features": oa.FEATURES_MAX_MB, "change": oa.CHANGE_MAX_MB}}


@app.get("/api/own/file/{name}")
def own_file(name: str):
    from src import own_area as oa

    if name not in OWN_DOWNLOADS or not (oa.EXAMPLES / name).exists():   # only the listed example files
        raise HTTPException(404, "no such example file")
    return FileResponse(oa.EXAMPLES / name, media_type="image/tiff", filename=name)


@app.post("/api/own/run")
async def own_run(mode: str = Form("new"), example: str = Form(""), refresh: bool = Form(False),
                  features: UploadFile | None = File(None), train: UploadFile | None = File(None),
                  test: UploadFile | None = File(None), features_example: str = Form(""),
                  train_event: str = Form(""), test_event: str = Form("")):
    """Start a job (examples, uploaded files or events from the event list); poll /api/own/job/<id>.
    Everything stays on this computer."""
    import shutil

    from src import own_area as oa

    cache = None
    if example:
        if example not in OWN_EXAMPLES:
            raise HTTPException(404, f"unknown example {example!r}")
        ex = OWN_EXAMPLES[example]
        mode = ex["mode"]
        paths = _example_paths(ex)
        missing = [p.name for p in paths.values() if not p.exists()]
        if missing:
            raise HTTPException(503, f"example files missing ({', '.join(missing)}); run "
                                     "python scripts/make_own_area_examples.py")
        cache = oa.JOBS / "examples" / f"{example}.json"
        key = _own_cache_key(example)
        if cache.exists() and not refresh:
            try:
                out = json.loads(cache.read_text(encoding="utf-8"))
            except (OSError, json.JSONDecodeError):
                out = {}
            if out.get("cache_key") == key:
                job = {"id": uuid.uuid4().hex, "mode": mode, "state": "done", "pct": 100, "stage": "done",
                       "result": out | {"cached": True}}
                _jobs[job["id"]] = job
                return {"job": job["id"], "mode": mode}
    if mode not in ("new", "history"):
        raise HTTPException(400, "mode must be 'new' or 'history'")
    job_id = uuid.uuid4().hex
    workdir = oa.JOBS / "jobs" / job_id
    workdir.mkdir(parents=True, exist_ok=True)
    if not example:
        from src import events as evs

        if mode == "history" and train_event and train_event == test_event:
            shutil.rmtree(workdir, ignore_errors=True)
            return _error_job(mode, oa.InputError("same_event", "the flood used to score the guess must differ from "
                                                  "the flood the model learns from"))
        if features is None and features_example not in OWN_FEATURES:
            shutil.rmtree(workdir, ignore_errors=True)
            raise HTTPException(400, "upload the 14-feature file")
        if mode == "history" and train is None and not train_event:
            shutil.rmtree(workdir, ignore_errors=True)
            raise HTTPException(400, "'Has a flood history' needs the earlier flood map")
        paths = {"features": workdir / "features.tif" if features is not None else oa.EXAMPLES / features_example}
        for key, ev_id in (("train", train_event if mode == "history" else ""), ("test", test_event)):
            if ev_id:
                try:
                    paths[key] = evs.event_change(ev_id)
                except KeyError:
                    shutil.rmtree(workdir, ignore_errors=True)
                    raise HTTPException(404, f"unknown flood event {ev_id!r}") from None
        try:
            if features is not None:
                await _save_upload(features, paths["features"], oa.FEATURES_MAX_MB, "14-feature file")
            if train is not None and mode == "history" and "train" not in paths:
                paths["train"] = workdir / "train.tif"
                await _save_upload(train, paths["train"], oa.CHANGE_MAX_MB, "earlier flood map")
            if test is not None and "test" not in paths:
                paths["test"] = workdir / "test.tif"
                await _save_upload(test, paths["test"], oa.CHANGE_MAX_MB, "test flood map")
        except HTTPException:
            shutil.rmtree(workdir, ignore_errors=True)
            raise
    job = {"id": job_id, "mode": mode, "state": "queued", "pct": 0, "stage": "queued", "created": time.time()}
    _jobs[job_id] = job
    while len(_jobs) > 20:
        _jobs.popitem(last=False)
    if cache is not None:
        job["cache_key"] = _own_cache_key(example)

    def work():
        _own_job(job, mode, paths, workdir, None)
        if cache is not None and job["state"] == "done":
            job["result"]["cache_key"] = job["cache_key"]
            cache.parent.mkdir(parents=True, exist_ok=True)
            cache.write_text(json.dumps(job["result"]), encoding="utf-8")

    threading.Thread(target=work, daemon=True).start()
    return {"job": job_id, "mode": mode}


def _error_job(mode: str, err) -> dict:
    """A job that failed before it started (so the page shows the message like any other job error)."""
    job = {"id": uuid.uuid4().hex, "mode": mode, "state": "error", "pct": 0, "stage": "error", "error": str(err),
           "error_code": getattr(err, "code", None), "error_params": getattr(err, "params", None)}
    _jobs[job["id"]] = job
    return {"job": job["id"], "mode": mode}


# --------------------------------------------------------------------------- flood events (src/events.py)

PAIR_STAGE_PCT = {"validate": (0, 5), "water_before": (5, 45), "water_during": (45, 85), "change": (85, 100)}


def _img_url(a: np.ndarray, jpeg: bool = False) -> str:
    import base64

    from app.render import jpeg_bytes, png_bytes

    if jpeg:
        return "data:image/jpeg;base64," + base64.b64encode(jpeg_bytes(a)).decode("ascii")
    return "data:image/png;base64," + base64.b64encode(png_bytes(a)).decode("ascii")


def _wa_images(pics: dict) -> dict:
    return {k: _img_url(a, jpeg=k.startswith("radar")) for k, a in pics.items()}


def _file_url(p: Path) -> str:
    import base64

    kind = "jpeg" if p.suffix == ".jpg" else "png"
    return f"data:image/{kind};base64," + base64.b64encode(p.read_bytes()).decode("ascii")


@lru_cache(maxsize=8)
def _builtin_view(event_id: str, mtime_ns: int) -> dict:
    """The "Real floods" tabs of a built-in event without its own card: from its change map (+ radar if on disk)."""
    from src import events as evs

    p = evs.event_change(event_id)
    with rasterio.open(p) as src:
        c, transform, crs = src.read(1), src.transform, src.crs
    vb, vd = evs.builtin_radar(event_id)
    nums, pics = evs.wa_view(c, transform, crs, vh_before=vb, vh_during=vd, max_px=DISPLAY_PX)
    return nums | {"images": _wa_images(pics)}


@app.get("/api/events")
def events_list():
    from src import events as evs

    return evs.list_events()


@app.get("/api/events/{event_id}/view")
def event_view(event_id: str):
    from src import events as evs

    try:
        e = evs.get_event(event_id)
        p = evs.event_change(event_id)
    except KeyError:
        raise HTTPException(404, "unknown flood event") from None
    if e["builtin"]:
        if e.get("wa_sample"):     # the page shows its "Real floods" card (assets/whole_area.json) as it is
            return e
        return e | {"view": _builtin_view(event_id, p.stat().st_mtime_ns)}
    v = evs.load_view(p.parent)
    if v is None:
        with rasterio.open(p) as src:
            nums, pics = evs.wa_view(src.read(1), src.transform, src.crs, max_px=DISPLAY_PX)
        return e | {"view": nums | {"images": _wa_images(pics)}}
    nums, files = v
    return e | {"view": nums | {"images": {k: _file_url(f) for k, f in files.items()}}}


@app.get("/api/report/{event}")
def flood_report(event: str):
    """A saved flood report (docs/laporan_sap/hasil/, worded by an LLM in SAP generative AI hub). No LLM is called here."""
    from src import flood_report as fr

    if event not in fr.EVENTS:
        raise HTTPException(404, "no report for this event")
    return fr.site_report(event)


@app.delete("/api/events/{event_id}")
def event_delete(event_id: str):
    from src import events as evs

    try:
        evs.delete_event(event_id)
    except PermissionError as e:
        raise HTTPException(403, str(e)) from None
    except KeyError:
        raise HTTPException(404, "unknown flood event") from None
    return {"deleted": event_id}


class SaveEventRequest(BaseModel):
    pending: str
    title: str
    before_date: str
    during_date: str


@app.post("/api/events/save")
def event_save(req: SaveEventRequest):
    from src import events as evs
    from src import own_area as oa

    try:
        return evs.save_event(req.pending, req.title, req.before_date, req.during_date)
    except KeyError:
        raise HTTPException(404, "this result is no longer available; run the radar pair again") from None
    except oa.InputError as e:
        raise HTTPException(400, str(e)) from None


def _pair_job(job: dict, paths: dict, title: str, dates: tuple, workdir: Path, pending_dir: Path, pending_id: str):
    import shutil

    from src import events as evs
    from src import own_area as oa

    def progress(stage, done, total):
        lo, hi = PAIR_STAGE_PCT.get(stage, (job["pct"], job["pct"]))
        job.update(stage=stage, pct=lo + (hi - lo) * (done / max(total, 1)))

    try:
        evs.check_title(title)
        evs.check_dates(*dates)
        job.update(state="waiting", stage="waiting")
        loaded = get_models("e1_unet_s1")
        _loaded.add("e1_unet_s1")
        with _model_lock:   # one GPU job at a time
            job.update(state="running", started=time.time())
            res = evs.run_pair(paths["before"], paths["during"], loaded, pending_dir, progress)
        a = res["arrays"]
        vh = {k: _read_s1(paths[k])[0][S1_BANDS.index("VH")] for k in ("before", "during")}
        with rasterio.open(pending_dir / "change.tif") as src:
            transform, crs = src.transform, src.crs
        nums, pics = evs.wa_view(a["change"], transform, crs, a["before"], a["during"], vh["before"][:a["change"].shape[0], :a["change"].shape[1]],
                                 vh["during"], max_px=DISPLAY_PX)
        evs.save_view(pending_dir, nums, pics)        # kept with the event if the user saves it
        job.update(state="done", pct=100, result=res["summary"] | {
            "view": nums | {"images": _wa_images(pics)}, "pending": pending_id, "title": title,
            "before_date": dates[0], "during_date": dates[1], "device": str(device())})
    except oa.InputError as e:
        job.update(state="error", error=str(e), error_code=e.code, error_params=e.params)
        shutil.rmtree(pending_dir, ignore_errors=True)
    except HTTPException as e:
        job.update(state="error", error=str(e.detail))
        shutil.rmtree(pending_dir, ignore_errors=True)
    except Exception as e:  # noqa: BLE001
        job.update(state="error", error=f"{type(e).__name__}: {e}")
        shutil.rmtree(pending_dir, ignore_errors=True)
    finally:
        job["finished"] = time.time()
        shutil.rmtree(workdir, ignore_errors=True)   # the raw radar is never kept


@app.post("/api/pair/run")
async def pair_run(title: str = Form(""), before_date: str = Form(""), during_date: str = Form(""),
                   before: UploadFile | None = File(None), during: UploadFile | None = File(None)):
    """Radar before + radar during -> E1 change map (poll /api/own/job/<id>; then /api/events/save)."""
    import shutil

    from src import events as evs
    from src import own_area as oa

    if before is None or during is None:
        raise HTTPException(400, "upload both radar scenes (before and during the flood)")
    job_id = uuid.uuid4().hex
    workdir = oa.JOBS / "pairs" / job_id
    workdir.mkdir(parents=True, exist_ok=True)
    paths = {"before": workdir / "before.tif", "during": workdir / "during.tif"}
    try:
        await _save_upload(before, paths["before"], evs.S1_MAX_MB, "radar before")
        await _save_upload(during, paths["during"], evs.S1_MAX_MB, "radar during")
    except HTTPException:
        shutil.rmtree(workdir, ignore_errors=True)
        raise
    pending_id, pending_dir = evs.new_pending()
    job = {"id": job_id, "mode": "pair", "state": "queued", "pct": 0, "stage": "queued", "created": time.time()}
    _jobs[job_id] = job
    while len(_jobs) > 20:
        _jobs.popitem(last=False)
    threading.Thread(target=_pair_job, args=(job, paths, title, (before_date, during_date), workdir, pending_dir,
                                              pending_id), daemon=True).start()
    return {"job": job_id, "mode": "pair"}


@app.get("/api/own/job/{job_id}")
def own_job(job_id: str):
    job = _jobs.get(job_id)
    if job is None:
        raise HTTPException(404, "unknown job (the server may have restarted); run it again")
    out = {k: job.get(k) for k in ("id", "mode", "state", "stage", "pct", "error", "error_code", "error_params")}
    if job.get("started"):
        out["elapsed_s"] = (job.get("finished") or time.time()) - job["started"]
    if job["state"] == "done":
        out["result"] = job["result"]
    return out


@app.middleware("http")
async def _revalidate_static(request, call_next):
    """Make browsers re-check the page, script and data on each load, so a rebuild always shows."""
    response = await call_next(request)
    if not request.url.path.startswith("/api/"):
        response.headers.setdefault("Cache-Control", "no-cache")
    return response


app.mount("/", StaticFiles(directory=STATIC, html=True), name="static")


def main() -> None:
    import uvicorn

    ap = argparse.ArgumentParser(description="Serve the project website locally.")
    ap.add_argument("--host", default="127.0.0.1")
    ap.add_argument("--port", type=int, default=8000)
    ap.add_argument("--device", default=None, help="cuda or cpu (default: cuda if available)")
    ap.add_argument("--warm", nargs="*", default=["e1_unet_s1"], help="experiments to load at start-up")
    args = ap.parse_args()
    if args.device:
        _state["device"] = torch.device(args.device)
    if not (ASSETS / "results.json").exists():
        print("note: site data not built yet; run  python -m app.build_assets")
    for exp in args.warm:
        try:
            warmup(exp)
            print(f"loaded {exp} on {device()}")
        except HTTPException as e:
            print(f"could not load {exp}: {e.detail}")
    print(f"open http://{args.host}:{args.port}")
    uvicorn.run(app, host=args.host, port=args.port, log_level="warning")


if __name__ == "__main__":
    main()
