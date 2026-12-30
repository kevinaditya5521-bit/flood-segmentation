"""Phase 17: the tuned radar model (SegFormer, trained on Kaggle in Phase 16) against E1, E7 and Otsu. No training.

    python scripts/phase17_radar_model.py            # -> outputs/radar_optimal/compare_*.csv, mmflood figures

Every model is used with its own fixed recipe:
- new: 3 seeds, 8 flips/rotations, the threshold chosen on validation (final_test.json);
- E1 and E7: 3 seeds, threshold 0.5, no flips (the case-study and website path);
- Otsu: VH, one threshold per chip or scene.
Three sets of labelled data:
- the 128 Sen1Floods11 test chips (data/radar_optimal/test_*.npy);
- the six MMFlood scenes of Phase 10, with the same masks and scoring (flood only, permanent water left out);
- the approved Indonesian labels of Phase 11: a side check, not a benchmark (few chips, automatic labels).
"""

from __future__ import annotations

import importlib.util
import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import rasterio
import torch

REPO = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO))
sys.path.insert(0, str(REPO / "scripts"))

import phase10_mmflood as mm  # noqa: E402
from eval_indo_labels import load_approved  # noqa: E402
from src.baselines import otsu_from_vh  # noqa: E402
from src.data.stats import load_stats  # noqa: E402
from src.predict import _Stitcher, area_km2, load_runs, predict_array, tile_offsets  # noqa: E402
from src.utils.paths import resolve_path  # noqa: E402

spec = importlib.util.spec_from_file_location("radar_opt", REPO / "training" / "radar_optimal" / "radar_opt.py")
R = importlib.util.module_from_spec(spec)
spec.loader.exec_module(R)

OUT = REPO / "outputs" / "radar_optimal"
OLD = {"E1": "e1_unet_s1", "E7": "e7_deeplab_s1"}
NEW = "SegFormer (new)"


def load_new(out: Path = OUT):
    rep = json.loads((out / "final_test.json").read_text())
    arch = rep["model"].split("-")[0]
    nets = []
    for s in range(rep["ensemble"]):
        n = R.build(arch, None)
        n.load_state_dict(torch.load(out / f"{rep['model']}-s{s}.pth", map_location="cpu", weights_only=True))
        nets.append(n.to(R.DEV).eval())
    return nets, rep["threshold"], rep


def new_mask(nets, thr: float, db: np.ndarray, tile: int = 512, overlap: int = 64) -> np.ndarray:
    """Water mask (0/1) for a [2, H, W] dB scene (NaN = no data): tiles with overlap, averaged."""
    h, w = db.shape[1:]
    x = np.clip(db, *R.CLIP).astype(np.float32)
    x[:, ~np.isfinite(db).all(axis=0)] = np.nan
    x = np.pad(x, ((0, 0), (0, max(0, tile - h)), (0, max(0, tile - w))), constant_values=np.nan)
    st = _Stitcher((h, w), tile)
    for r, c in tile_offsets((h, w), tile, overlap):
        t = torch.from_numpy(x[None, :, r:r + tile, c:c + tile].copy()).to(R.DEV)
        st.add((sum(R.probs(n, t, tta=True) for n in nets) / len(nets))[0].cpu().numpy(), (r, c))
    return (st.result() > thr).astype(np.uint8)


def metrics(tp, fp, fn) -> dict:
    return R.score(tp, fp, fn)


def boot(c: np.ndarray, n: int = 2000) -> list:
    rng = np.random.default_rng(0)
    return [float(q) for q in np.percentile([R.score(*c[rng.integers(len(c), size=len(c))].sum(0))["iou"] for _ in range(n)], [2.5, 97.5])]


def boot_diff(a: np.ndarray, b: np.ndarray, n: int = 2000) -> list:
    rng, d = np.random.default_rng(0), []
    for _ in range(n):
        i = rng.integers(len(a), size=len(a))
        d.append(R.score(*a[i].sum(0))["iou"] - R.score(*b[i].sum(0))["iou"])
    return [float(q) for q in np.percentile(d, [2.5, 97.5])]


def chips(nets, thr, old) -> tuple[pd.DataFrame, pd.DataFrame]:
    g = R.Group(REPO / "data" / "radar_optimal", "test")
    y = np.array(g.y)
    one = lambda p, i: R.counts(p[None], y[i:i + 1], 0.5)[0]
    cnt = {k: [] for k in ["Otsu", *old, NEW]}
    for i in range(len(g.ids)):
        db = np.array(g.x[i], np.float32)
        cnt["Otsu"].append(one(otsu_from_vh(db[1]) == 1, i))
        for k, (models, cfg, dev) in old.items():
            st = load_stats(resolve_path(cfg["data"]["stats"]))["s1"]
            m, s = (np.array(st[q], np.float32)[:, None, None] for q in ("mean", "std"))         # bands VV, VH
            x = np.nan_to_num((np.clip(db, *cfg["data"]["sar_clip"]) - m) / s, nan=0.0).astype(np.float32)
            cnt[k].append(one(predict_array(models, x, dev), i))
        cnt[NEW].append(one(new_mask(nets, thr, db).astype(np.float32), i))
    cnt = {k: np.array(v) for k, v in cnt.items()}
    rows, diffs = [], []
    for name, f in R.GROUPS.items():
        m = np.array([f(i) for i in g.ids], bool)
        for k, c in cnt.items():
            lo, hi = boot(c[m])
            rows.append({"group": name, "chips": int(m.sum()), "model": k, **metrics(*c[m].sum(0)), "iou_lo": lo, "iou_hi": hi})
        for k in ("Otsu", *old):
            lo, hi = boot_diff(cnt[NEW][m], cnt[k][m])
            diffs.append({"group": name, "new_minus": k, "lo": lo, "hi": hi})
    return pd.DataFrame(rows), pd.DataFrame(diffs)


def mmflood(nets, thr) -> pd.DataFrame:
    rows = []
    act = json.loads((mm.D / "activations.json").read_text(encoding="utf-8"))
    for name, scenes in mm.SETS.items():
        before = pd.read_csv(mm.OUT / ("results.csv" if name == "first" else f"results_{name}.csv"))
        before = before[before["res"] == "10m"]
        for code, folder, stem in scenes:
            base = mm.D / "mmflood" / folder
            lin, prof = mm.read(base / "s1_raw" / f"{stem}.tif")
            ems = mm.read(base / "mask" / f"{stem}.tif")[0][0] >= 0.5
            hydro = mm.onto(base / "hydro" / f"{stem}.tif", prof)
            db = mm.to_db(lin)[:2]
            valid = np.isfinite(db).all(axis=0)
            truth, land = (ems & (hydro != 1)).astype(np.uint8), valid & (hydro != 1)
            dem = mm.read(base / "DEM" / f"{stem}.tif")[0][0]
            sea = (dem <= 0) & ~ems & (hydro != 1) if dem.shape == ems.shape else np.zeros_like(ems)
            pred = new_mask(nets, thr, db)
            a, b = mm.score(pred, truth, land), mm.score(pred, truth, land & ~sea)
            head = {"set": name, "scene": stem, "country": act[code]["country"]}
            for r in before[before["emsr"] == code].to_dict("records"):
                rows.append({**head, "model": r["model"], "iou": r["flood_iou"], "precision": r["flood_precision"],
                             "recall": r["flood_recall"], "iou_nosea": r["flood_iou_nosea"], "pred_km2": r["pred_flood_km2"],
                             "ems_km2": r["ems_flood_km2"]})
            T, C = prof["transform"], prof["crs"]
            rows.append({**head, "model": NEW, "iou": a["iou"], "precision": a["precision"], "recall": a["recall"],
                         "iou_nosea": b["iou"], "pred_km2": area_km2((pred == 1) & land, T, C), "ems_km2": area_km2((truth == 1) & valid, T, C)})
            mm.figure(f"{code} ({act[code]['country']})", db[1], pred, ems.astype(np.uint8), hydro, valid,
                      mm.FIG / f"{stem}_radar_new_ems.png", title=f"{NEW} prediction (blue = water)")
    df = pd.DataFrame(rows)
    p, r = df["precision"].fillna(0), df["recall"].fillna(0)
    df["f1"] = np.where(p + r > 0, 2 * p * r / (p + r).where(p + r > 0, 1), 0)
    return df


def indonesia(nets, thr) -> pd.DataFrame:
    root = REPO / "data" / "indo_labels"
    old = pd.read_csv(REPO / "outputs" / "indo_labels" / "scores_approved.csv")
    ok = load_approved()
    rows = old[["area", "chip", "cond", "model", "tp", "fp", "fn"]].to_dict("records")
    for area, info in json.loads((root / "chips.json").read_text(encoding="utf-8")).items():
        for c in info.get("chips", []):
            for cond in ("before", "during"):
                if (c["id"], cond) not in ok:
                    continue
                with rasterio.open(root / area / f"{c['id']}_{cond}_label.tif") as s:
                    lab = s.read(1)
                with rasterio.open(root / area / f"{c['id']}_{cond}_s1.tif") as s:
                    db = s.read().astype(np.float32)[:2]
                db[db <= -9999] = np.nan
                valid = (lab >= 0) & np.isfinite(db).all(axis=0)
                p, t = new_mask(nets, thr, db) == 1, lab == 1
                rows.append({"area": area, "chip": c["id"], "cond": cond, "model": NEW, "tp": int((p & t & valid).sum()),
                             "fp": int((p & ~t & valid).sum()), "fn": int((~p & t & valid).sum())})
    return pd.DataFrame(rows)


def main() -> None:
    nets, thr, rep = load_new()
    pd.set_option("display.width", 200)
    old = {k: load_runs([REPO / "outputs" / f"{v}_s{s}" for s in (42, 0, 1)], None) for k, v in OLD.items()}
    t, d = chips(nets, thr, old)
    t.to_csv(OUT / "compare_test.csv", index=False)
    d.to_csv(OUT / "compare_test_diff.csv", index=False)
    here = t[(t["group"] == "test128") & (t["model"] == NEW)]["iou"].iloc[0]
    print(f"new model on 128 test chips: here {here:.4f}, on Kaggle {rep['test128']['iou']:.4f}")
    print(t.round(3).to_string(index=False)); print(d.round(3).to_string(index=False))
    m = mmflood(nets, thr)
    m.to_csv(OUT / "compare_mmflood.csv", index=False)
    print(m.round(3).to_string(index=False))
    print(m.groupby(["set", "model"])[["iou", "f1", "precision", "recall", "iou_nosea"]].mean().round(3).to_string())
    i = indonesia(nets, thr)
    i.to_csv(OUT / "compare_indonesia.csv", index=False)
    for by in (["model"], ["cond", "model"], ["area", "cond", "model"]):
        s = i.groupby(by)[["tp", "fp", "fn"]].sum().reset_index()
        print(pd.concat([s, pd.DataFrame([metrics(*x) for x in s[["tp", "fp", "fn"]].itertuples(index=False)])], axis=1).round(3).to_string(index=False))


if __name__ == "__main__":
    main()
