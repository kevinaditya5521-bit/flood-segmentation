"""Phase 12: water detection on Sen1Floods11 chips the models have never seen. No retraining.

    python scripts/phase12_unseen.py fetch    # Bolivia (all) + up to 30 leftover chips -> data/unseen/ + manifest.json
    python scripts/phase12_unseen.py select   # the 4 web examples, from the LABELS only (rule below)
    python scripts/phase12_unseen.py score    # E1, E7, Otsu VH -> outputs/unseen/*.csv
    python scripts/phase12_unseen.py chips    # app/static/assets/unseen_chips.json: the 45 chips for "Try the model"

Chips:
- Bolivia: every hand-labelled Bolivia chip. Sen1Floods11 holds this whole event out of its splits.
- Leftover: hand-labelled chips in the official train, valid or test splits that are NOT in our data/work/splits
  (our 100 train, 30 valid, 30 test). The models never trained, validated or were scored on them.
  - 3 per country, drawn with random.Random(0) from each country's sorted list, at most 30.
- Overlap with data/work/splits is checked by chip ID and written to the manifest; it must be empty.

Web examples, fixed before any score was computed (`select` runs before `score` and reads labels only):
- Bolivia A: the Bolivia chip with the largest water share (label water / valid label pixels).
- Bolivia B: the Bolivia chip whose water share is closest to the Bolivia median.
- Other country: the leftover chip with the largest water share (leftover chips are never from Bolivia).
- Not flooded: among leftover chips with < 0.5% water and < 20% NoData, one drawn with random.Random(0).
Scores are shown as they come, good or bad.
"""

from __future__ import annotations

import csv
import io
import json
import random
import sys
from pathlib import Path

import numpy as np

REPO = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO))
sys.path.insert(0, str(REPO / "scripts"))

OUT = REPO / "data" / "unseen"
RES = REPO / "outputs" / "unseen"
ASSETS = REPO / "app" / "static" / "assets" / "unseen"
LAYERS = ["S1Hand", "S2Hand", "LabelHand"]
PER_COUNTRY, MAX_LEFT, SEED = 3, 30, 0


def ours() -> set[str]:
    from fetch_subset import chip_ids_from_split
    ids = set()
    for f in (REPO / "data" / "work" / "splits").glob("*.csv"):
        ids |= set(chip_ids_from_split(f.read_bytes()))
    return ids


def fetch_chips() -> dict:
    import fetch_subset as fs
    official = {s: fs.chip_ids_from_split(fs.fetch(f"{fs.SPLIT_DIR}/{n}")) for s, n in fs.SPLIT_FILES.items()}
    mine = ours()
    bolivia = sorted(set(official["bolivia"]))
    pool = sorted((set(official["train"]) | set(official["valid"]) | set(official["test"])) - mine)
    by_country: dict[str, list[str]] = {}
    for cid in pool:
        by_country.setdefault(cid.split("_")[0], []).append(cid)
    rng = random.Random(SEED)
    left = []
    for country in sorted(by_country):
        ids = sorted(by_country[country])
        left += sorted(rng.sample(ids, min(PER_COUNTRY, len(ids))))
    left = left[:MAX_LEFT]
    overlap = {"bolivia_vs_ours": sorted(set(bolivia) & mine), "leftover_vs_ours": sorted(set(left) & mine),
               "bolivia_in_official_splits": sorted(set(bolivia) & (set(official["train"]) | set(official["valid"]) | set(official["test"])))}
    assert not any(overlap.values()), overlap
    print(f"ours: {len(mine)} chips; official train/valid/test: {sum(len(set(official[s])) for s in ('train', 'valid', 'test'))}; "
          f"leftover pool {len(pool)}; Bolivia {len(bolivia)}; overlap: {overlap}")
    for layer in LAYERS:
        (OUT / layer).mkdir(parents=True, exist_ok=True)
    for cid in bolivia + left:
        for layer in LAYERS:
            dest = OUT / layer / f"{cid}_{layer}.tif"
            if not dest.exists():
                fs.download_file(f"{fs.DATA_DIR}/{layer}/{cid}_{layer}.tif", dest)
    mb = sum(p.stat().st_size for p in OUT.rglob("*.tif")) / 1e6
    man = {"source": fs.BASE, "layers": LAYERS, "bolivia": bolivia, "leftover": left,
           "leftover_rule": f"{PER_COUNTRY} per country, random.Random({SEED}) over each country's sorted chips not in data/work/splits",
           "leftover_pool_size": len(pool), "countries": sorted(by_country), "ours_n": len(mine), "overlap_check": overlap,
           "total_mb": round(mb, 1)}
    (OUT / "manifest.json").write_text(json.dumps(man, indent=1), encoding="utf-8")
    print(f"downloaded {len(bolivia)} Bolivia + {len(left)} leftover chips, {mb:.0f} MB")
    return man


def read_label(cid: str) -> np.ndarray:
    import rasterio
    with rasterio.open(OUT / "LabelHand" / f"{cid}_LabelHand.tif") as s:
        return s.read(1)


def water_share(lab: np.ndarray) -> tuple[float, float]:
    valid = lab >= 0
    return float((lab == 1).sum()) / max(1, int(valid.sum())), float((~valid).mean())


def select() -> dict:
    man = json.loads((OUT / "manifest.json").read_text(encoding="utf-8"))
    info = {cid: water_share(read_label(cid)) for cid in man["bolivia"] + man["leftover"]}
    bol = sorted(man["bolivia"], key=lambda c: (-info[c][0], c))
    med = float(np.median([info[c][0] for c in man["bolivia"]]))
    a = bol[0]
    b = min((c for c in man["bolivia"] if c != a), key=lambda c: (abs(info[c][0] - med), c))
    other = max(man["leftover"], key=lambda c: (info[c][0], c))
    dry_pool = sorted(c for c in man["leftover"] if info[c][0] < 0.005 and info[c][1] < 0.20)
    dry = random.Random(SEED).choice(dry_pool) if dry_pool else None
    sel = {"rule": __doc__.split("Web examples")[1].split("Scores are shown")[0].strip(), "bolivia_median_water": med,
           "examples": [
               {"key": "bolivia_a", "chip": a, "group": "bolivia", "water": info[a][0], "nodata": info[a][1]},
               {"key": "bolivia_b", "chip": b, "group": "bolivia", "water": info[b][0], "nodata": info[b][1]},
               {"key": "other", "chip": other, "group": "leftover", "water": info[other][0], "nodata": info[other][1]},
           ] + ([{"key": "dry", "chip": dry, "group": "leftover", "water": info[dry][0], "nodata": info[dry][1], "dry": True}] if dry else []),
           "dry_pool": dry_pool}
    RES.mkdir(parents=True, exist_ok=True)
    (RES / "selection.json").write_text(json.dumps(sel, indent=1), encoding="utf-8")
    for e in sel["examples"]:
        print(e)
    return sel


def predict_all(cid: str, loaded: dict) -> dict:
    import rasterio
    from src import region as rg
    from src.baselines import otsu_from_vh
    s1 = OUT / "S1Hand" / f"{cid}_S1Hand.tif"
    with rasterio.open(s1) as s:
        vh = s.read(2).astype(np.float32)
    vh[~np.isfinite(vh)] = np.nan
    out = {k: (rg.water_mask(m, s1) == 1).astype(np.uint8) for k, m in loaded.items()}
    out["Otsu VH"] = otsu_from_vh(vh)
    return out


def counts(pred, lab) -> dict:
    v = lab >= 0
    p, t = (pred == 1) & v, (lab == 1) & v
    return {"tp": int((p & t).sum()), "fp": int((p & ~t).sum()), "fn": int((~p & t).sum()), "tn": int((~p & ~t & v).sum())}


def met(tp, fp, fn, tn=0) -> dict:
    return {"iou": tp / (tp + fp + fn) if tp + fp + fn else None, "precision": tp / (tp + fp) if tp + fp else None,
            "recall": tp / (tp + fn) if tp + fn else None, "false_water_frac": fp / (fp + tn) if fp + tn else None}


def score() -> None:
    import pandas as pd
    from src.predict import load_runs
    man = json.loads((OUT / "manifest.json").read_text(encoding="utf-8"))
    loaded = {k: load_runs([REPO / "outputs" / f"{v}_s{s}" for s in (42, 0, 1)], None)
              for k, v in {"E1": "e1_unet_s1", "E7": "e7_deeplab_s1"}.items()}
    rows = []
    for group, ids in (("bolivia", man["bolivia"]), ("leftover", man["leftover"])):
        for cid in ids:
            lab = read_label(cid)
            w, nd = water_share(lab)
            for model, pred in predict_all(cid, loaded).items():
                c = counts(pred, lab)
                rows.append({"group": group, "chip": cid, "country": cid.split("_")[0], "model": model,
                             "label_water": w, "nodata": nd, **c, **met(**c)})
    df = pd.DataFrame(rows)
    RES.mkdir(parents=True, exist_ok=True)
    df.to_csv(RES / "per_chip.csv", index=False)
    out = []
    for name, sub in (("Bolivia", df[df.group == "bolivia"]), ("Leftover", df[df.group == "leftover"]), ("All", df)):
        for model, s in sub.groupby("model"):
            t = s[["tp", "fp", "fn", "tn"]].sum()
            out.append({"group": name, "model": model, "n_chips": s.chip.nunique(), **{k: int(v) for k, v in t.items()},
                        **met(t.tp, t.fp, t.fn, t.tn)})
    g = pd.DataFrame(out)
    g.to_csv(RES / "groups.csv", index=False)
    pd.set_option("display.width", 200)
    print(g.round(3).to_string(index=False))


def web() -> None:
    import pandas as pd
    import rasterio
    from PIL import Image
    from app.render import label_map, sar_grey, water_map
    from src.viz.plots import s2_rgb
    from src.predict import load_runs
    sel = json.loads((RES / "selection.json").read_text(encoding="utf-8"))
    pc = pd.read_csv(RES / "per_chip.csv")
    e1 = {"E1": load_runs([REPO / "outputs" / f"e1_unet_s1_s{s}" for s in (42, 0, 1)], None)}
    ASSETS.mkdir(parents=True, exist_ok=True)
    cards = []
    for e in sel["examples"]:
        cid = e["chip"]
        with rasterio.open(OUT / "S1Hand" / f"{cid}_S1Hand.tif") as s:
            vh = s.read(2).astype(np.float32)
        with rasterio.open(OUT / "S2Hand" / f"{cid}_S2Hand.tif") as s:
            s2 = s.read()
        lab = read_label(cid)
        pred = predict_all(cid, e1)["E1"]
        pred_map = pred.copy()
        pred_map[~np.isfinite(vh)] = 255
        imgs = {"vh": sar_grey(vh), "rgb": s2_rgb(s2), "label": label_map(lab), "e1": water_map(pred_map)}
        files = {}
        for k, arr in imgs.items():
            p = ASSETS / f"{cid}_{k}.{'jpg' if k in ('vh', 'rgb') else 'png'}"
            if arr.dtype != np.uint8:
                arr = (np.clip(arr, 0, 1) * 255).round().astype(np.uint8)
            im = Image.fromarray(arr).resize((384, 384), Image.NEAREST if k in ("label", "e1") else Image.BILINEAR)
            im.save(p, quality=82) if p.suffix == ".jpg" else im.save(p, optimize=True)
            files[k] = f"assets/unseen/{p.name}"
        r = pc[(pc.chip == cid) & (pc.model == "E1")].iloc[0]
        cards.append({**e, "country": cid.split("_")[0], "images": files,
                      "e1": {k: (None if pd.isna(r[k]) else float(r[k])) for k in ("iou", "precision", "recall", "false_water_frac")}})
    g = pd.read_csv(RES / "groups.csv")
    summary = {r.group: {"n_chips": int(r.n_chips), "iou": float(r.iou), "precision": float(r.precision), "recall": float(r.recall)}
               for r in g[g.model == "E1"].itertuples()}
    (ASSETS.parent / "unseen.json").write_text(json.dumps({"cards": cards, "e1_groups": summary}, indent=1), encoding="utf-8")
    mb = sum(p.stat().st_size for p in ASSETS.glob("*")) / 1e6
    print(f"{len(cards)} cards, assets {mb:.2f} MB")


def web_chips() -> None:
    """The 45 chips as a chip list for the website (same fields as assets/chips.json, plus group and example)."""
    import pandas as pd
    man = json.loads((OUT / "manifest.json").read_text(encoding="utf-8"))
    sel = json.loads((RES / "selection.json").read_text(encoding="utf-8"))
    pc = pd.read_csv(RES / "per_chip.csv")
    ex = {e["chip"]: e["key"] for e in sel["examples"]}
    chips = []
    for group, ids in (("bolivia", man["bolivia"]), ("leftover", man["leftover"])):
        for cid in ids:
            w, nd = water_share(read_label(cid))
            iou = {m: (None if pd.isna(v) else float(v)) for m, v in
                   pc[pc.chip == cid].set_index("model")["iou"].rename({"E1": "e1_unet_s1", "E7": "e7_deeplab_s1"}).items() if m != "Otsu VH"}
            chips.append({"id": cid, "country": cid.split("_")[0], "group": group, "has_s2": (OUT / "S2Hand" / f"{cid}_S2Hand.tif").exists(),
                          "water_frac": w, "nodata_frac": nd, "iou": iou, "example": ex.get(cid)})
    g = pd.read_csv(RES / "groups.csv")
    summary = {r.group: {"n_chips": int(r.n_chips), "iou": float(r.iou)} for r in g[g.model == "E1"].itertuples()}
    dest = REPO / "app" / "static" / "assets" / "unseen_chips.json"
    dest.write_text(json.dumps({"chips": chips, "e1_groups": summary, "selection_rule": sel["rule"]}, indent=1), encoding="utf-8")
    print(dest, len(chips), "chips")


if __name__ == "__main__":
    {"fetch": fetch_chips, "select": select, "score": score, "web": web, "chips": web_chips}[sys.argv[1] if len(sys.argv) > 1 else "fetch"]()
