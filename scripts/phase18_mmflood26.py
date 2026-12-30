"""Phase 18: choose between the three new radar models on 26 MMFlood events. No training.

    python scripts/phase18_mmflood26.py fetch    # the scenes, one at a time (about 170 MB, Zenodo limits parallel requests)
    python scripts/phase18_mmflood26.py run      # -> outputs/radar_optimal/mmflood26*.csv and figures

Rules, fixed in configs/tiers/mmflood26.json before any score:
- one scene per event of the MMFlood test split: the one with the most EMS flood, if it has at least 2 km²;
- Spain EMSR388 is left out: Sen1Floods11 holds the same flood (17 Sep 2019), so the models may have trained on it;
- the winner is the new model (U-Net, DeepLabV3+, SegFormer) with the highest mean flood IoU over the events.
E1 and Otsu are scored beside them. Scoring as in Phase 10: flood only, permanent water (hydro) left out. A scene
without a hydro file is scored with no permanent water, so a mean over the scenes that have one is also given.
"""

from __future__ import annotations

import json
import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd
import torch

REPO = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO))
sys.path.insert(0, str(REPO / "scripts"))

import phase10_mmflood as mm  # noqa: E402
import phase17_radar_model as p17  # noqa: E402
from mmflood_fetch import fetch  # noqa: E402
from src import region as rg  # noqa: E402
from src.baselines import otsu_from_vh  # noqa: E402
from src.predict import area_km2, load_runs  # noqa: E402

LIST = REPO / "configs" / "tiers" / "mmflood26.json"
OUT = REPO / "outputs" / "radar_optimal"
FIG = REPO / "outputs" / "figures" / "mmflood26"
NEW = {"U-Net (new)": "unet-radar-bce_dice-weak", "DeepLabV3+ (new)": "deeplabv3plus-radar-bce_dice-weak",
       "SegFormer (new)": "segformer-radar-bce_dice-weak"}


def files(stem: str) -> dict:
    folder = stem.rsplit("-", 1)[0]
    return {k: f"mmflood/{folder}/{k}/{stem}.tif" for k in ("s1_raw", "mask", "hydro", "DEM")}


def get_all() -> None:
    idx = {r["name"]: r for r in json.loads((mm.D / "zip_index.json").read_text(encoding="utf-8"))}
    for ev in json.loads(LIST.read_text(encoding="utf-8"))["events"]:
        for name in files(ev["scene"]).values():
            if name not in idx or (mm.D / name).exists():
                continue
            for k in range(6):
                try:
                    fetch(idx[name])
                    break
                except Exception as e:  # noqa: BLE001  (429 or a dropped connection: wait and try again)
                    print("  retry", name, type(e).__name__, e, flush=True)
                    time.sleep(20 * (k + 1))
            else:
                raise SystemExit(f"could not fetch {name}")
        print(ev["scene"], ev["country"], "ok", flush=True)


def load_model(tag: str, seeds=(0, 1, 2)) -> tuple[list, float]:
    rep = json.loads((OUT / "final_test.json").read_text())["experiments"][tag]
    nets = []
    for s in seeds:
        n = p17.R.build(tag.split("-")[0], None)
        n.load_state_dict(torch.load(OUT / f"{tag}-s{s}.pth", map_location="cpu", weights_only=True))
        nets.append(n.to(p17.R.DEV).eval())
    return nets, rep["threshold"]


def f1(p, r):
    return 2 * p * r / (p + r) if p and r else 0.0


def run() -> None:
    events = json.loads(LIST.read_text(encoding="utf-8"))["events"]
    new = {k: load_model(t) for k, t in NEW.items()}
    e1 = load_runs([REPO / "outputs" / f"e1_unet_s1_s{s}" for s in (42, 0, 1)], None)
    rows = []
    for ev in events:
        t0, f = time.time(), {k: mm.D / v for k, v in files(ev["scene"]).items()}
        lin, prof = mm.read(f["s1_raw"])
        prof = dict(prof, count=2)
        ems, hydro, db = mm.read(f["mask"])[0][0] >= 0.5, mm.onto(f["hydro"], prof), mm.to_db(lin)[:2]
        valid = np.isfinite(db).all(axis=0)
        truth, land = (ems & (hydro != 1)).astype(np.uint8), valid & (hydro != 1)
        dem = mm.read(f["DEM"])[0][0]
        sea = (dem <= 0) & ~ems & (hydro != 1) if dem.shape == ems.shape else np.zeros_like(ems)
        path = mm.PROC / f"{ev['scene']}_s1_db_10m.tif"
        mm.write_db(db, prof, path)
        preds = {"Otsu": otsu_from_vh(db[1]), "E1 (old U-Net)": rg.water_mask(e1, path)}
        path.unlink()
        preds.update({k: p17.new_mask(nets, thr, db) for k, (nets, thr) in new.items()})
        for k, p in preds.items():
            a, b = mm.score(p, truth, land), mm.score(p, truth, land & ~sea)
            rows.append({"emsr": ev["emsr"], "country": ev["country"], "scene": ev["scene"], "hydro": f["hydro"].exists(), "model": k,
                         "iou": a["iou"], "f1": f1(a["precision"], a["recall"]), "precision": a["precision"] or 0.0, "recall": a["recall"],
                         "tp": a["tp"], "fp": a["fp"], "fn": a["fn"], "iou_nosea": b["iou"],
                         "pred_km2": area_km2((p == 1) & land, prof["transform"], prof["crs"]),
                         "ems_km2": area_km2((truth == 1) & valid, prof["transform"], prof["crs"])})
        k = max(NEW, key=lambda q: next(r["iou"] for r in reversed(rows) if r["model"] == q))
        mm.figure(f"{ev['emsr']} ({ev['country']})", db[1], preds[k], ems.astype(np.uint8), hydro, valid, FIG / f"{ev['scene']}.png",
                  title=f"{k} prediction (blue = water)")
        print(ev["scene"], ev["country"], {q: round(r["iou"], 3) for r in rows[-len(preds):] for q in [r["model"]]}, f"{time.time() - t0:.0f} s", flush=True)
    df = pd.DataFrame(rows)
    df.to_csv(OUT / "mmflood26.csv", index=False)
    print(summary(df).round(3).to_string(index=False))


def summary(df: pd.DataFrame) -> pd.DataFrame:
    """Mean per event with a bootstrap over the events, and the paired difference to E1."""
    t = df.pivot(index="scene", columns="model", values="iou")
    i = np.random.default_rng(0).integers(len(t), size=(5000, len(t)))
    has = df.drop_duplicates("scene").set_index("scene")["hydro"].reindex(t.index)
    out = []
    for m in t.columns:
        d = df[df["model"] == m]
        x, base = t[m].to_numpy(), t["E1 (old U-Net)"].to_numpy()
        lo, hi = np.percentile(x[i].mean(1), [2.5, 97.5])
        dlo, dhi = np.percentile((x - base)[i].mean(1), [2.5, 97.5])
        tp, fp, fn = d[["tp", "fp", "fn"]].sum()
        out.append({"model": m, "events": len(d), "iou": x.mean(), "lo": lo, "hi": hi, "f1": d["f1"].mean(), "precision": d["precision"].mean(),
                    "recall": d["recall"].mean(), "median_iou": np.median(x), "iou_nosea": d["iou_nosea"].mean(),
                    "iou_with_hydro": t[m][has].mean(), "pooled_iou": tp / (tp + fp + fn), "minus_e1_lo": dlo, "minus_e1_hi": dhi})
    out = pd.DataFrame(out).sort_values("iou", ascending=False)
    out.to_csv(OUT / "mmflood26_summary.csv", index=False)
    return out


if __name__ == "__main__":
    {"fetch": get_all, "run": run}[sys.argv[1]]()
