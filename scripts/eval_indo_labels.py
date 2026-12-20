"""Score E1 and Otsu VH against the Indonesian water labels (data/indo_labels/, Phase 11).

    python scripts/eval_indo_labels.py                  # -> outputs/indo_labels/scores.csv, scores_by_group.csv
    python scripts/eval_indo_labels.py --approved-only  # only chips approved in data/indo_labels/approval.csv

The final labels are the automatic v3 labels that a person approved chip by chip
(data/indo_labels/approval.csv, column disetujui = ya), after looking only at the 4-panel review images without
the model's prediction.

Run it again after correcting the labels in QGIS (data/indo_labels/README_QGIS.md).
- Each label's MD5 is compared with the first run (outputs/indo_labels/label_hashes.json), so the output says
  which labels a person has changed.
- The table says "label v3 automatic, not yet checked by a person" while no label has been changed by hand.
- Chips flagged "not usable" (NoData > 50%, label_summary_v3.json) are scored, but also left out in
  scores_by_group_usable.csv.

E1 uses the case-study path (src.region.water_mask: 3-seed ensemble, 512 px tiles, 64 px overlap, threshold 0.5)
on the chip's own S1 scene (the date paired with the S2 label). Otsu uses the chip's own VH threshold. Pixels
with label −1 or S1 NoData are ignored. TP/FP/FN are summed per chip, then per area and condition.
"""

from __future__ import annotations

import hashlib
import json
import sys
from pathlib import Path

import numpy as np
import rasterio

REPO = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO))

from src import region as rg  # noqa: E402
from src.baselines import otsu_from_vh  # noqa: E402

D = REPO / "data" / "indo_labels"
OUT = REPO / "outputs" / "indo_labels"


def score(pred: np.ndarray, label: np.ndarray, valid: np.ndarray) -> dict:
    p, t = (pred == 1) & valid, (label == 1) & valid
    tp, fp, fn = int((p & t).sum()), int((p & ~t).sum()), int((~p & t).sum())
    return {"tp": tp, "fp": fp, "fn": fn, "n_valid": int(valid.sum())}


def metrics(tp: int, fp: int, fn: int) -> dict:
    return {"iou": tp / (tp + fp + fn) if tp + fp + fn else None, "precision": tp / (tp + fp) if tp + fp else None,
            "recall": tp / (tp + fn) if tp + fn else None}


def load_approved(path: Path = D / "approval.csv") -> set[tuple[str, str]]:
    """(chip, condition) pairs whose 'disetujui' is 'ya' (case and spaces ignored)."""
    import csv
    if not path.exists():
        raise FileNotFoundError(f"{path} not found: run python scripts/indo_labels.py approval")
    with open(path, newline="", encoding="utf-8") as f:
        return {(r["chip"], r["kondisi"]) for r in csv.DictReader(f) if (r.get("disetujui") or "").strip().lower() == "ya"}


def main() -> None:
    import argparse
    import pandas as pd
    ap = argparse.ArgumentParser()
    ap.add_argument("--approved-only", action="store_true", help="score only chips approved in approval.csv")
    args = ap.parse_args()
    approved = load_approved() if args.approved_only else None
    from src.predict import load_runs
    chips = json.loads((D / "chips.json").read_text(encoding="utf-8"))
    summ = next((D / f"label_summary_v{v}.json" for v in (3, 2) if (D / f"label_summary_v{v}.json").exists()), None)
    usable = {(r["chip"], r["cond"]): r["usable"] for r in json.loads(summ.read_text(encoding="utf-8"))} if summ else {}
    runs = {"E1": "e1_unet_s1", "E7": "e7_deeplab_s1"}      # both radar-only, 3 seeds, the same path
    loaded = {k: load_runs([REPO / "outputs" / f"{v}_s{s}" for s in (42, 0, 1)], None) for k, v in runs.items()}
    OUT.mkdir(parents=True, exist_ok=True)
    hfile = OUT / "label_hashes.json"
    first = json.loads(hfile.read_text(encoding="utf-8")) if hfile.exists() else {}
    hashes, rows = {}, []
    for area, info in chips.items():
        for c in info.get("chips", []):
            for cond in ("before", "during"):
                lp, sp = D / area / f"{c['id']}_{cond}_label.tif", D / area / f"{c['id']}_{cond}_s1.tif"
                if not (lp.exists() and sp.exists()):
                    continue
                if approved is not None and (c["id"], cond) not in approved:
                    continue
                key = f"{area}/{lp.name}"
                hashes[key] = hashlib.md5(lp.read_bytes()).hexdigest()
                with rasterio.open(lp) as s:
                    label = s.read(1)
                with rasterio.open(sp) as s:
                    vh = s.read(2).astype(np.float32)
                vh[vh <= -9999] = np.nan
                valid = (label >= 0) & np.isfinite(vh)
                preds = [(k, (rg.water_mask(m, sp) == 1).astype(np.uint8)) for k, m in loaded.items()]
                for model, pred in preds + [("Otsu VH", otsu_from_vh(vh))]:
                    r = score(pred, label, valid)
                    rows.append({"area": area, "chip": c["id"], "kind": c["kind"], "cond": cond, "model": model,
                                 "label_water_pct": 100 * float(((label == 1) & valid).sum()) / max(1, int(valid.sum())),
                                 "label_water_px": int(((label == 1) & valid).sum()),
                                 "label_corrected": key in first and first[key] != hashes[key],
                                 "usable": usable.get((c["id"], cond), True), **r,
                                 **metrics(r["tp"], r["fp"], r["fn"])})
    if not first and approved is None:
        hfile.write_text(json.dumps(hashes, indent=1), encoding="utf-8")
    df = pd.DataFrame(rows)
    if df.empty:
        print("label v3 checked by the team (approved per chip): no approved chip yet")
        return
    suffix = "_approved" if approved is not None else ""
    df.to_csv(OUT / f"scores{suffix}.csv", index=False)
    def group(frame):
        g = frame.groupby(["area", "cond", "model"])[["tp", "fp", "fn"]].sum().reset_index()
        n = frame.drop_duplicates(["area", "chip", "cond"]).groupby(["area", "cond"]).size().rename("n_chips").reset_index()
        g = g.merge(n, on=["area", "cond"])
        return pd.concat([g, pd.DataFrame([metrics(*x) for x in g[["tp", "fp", "fn"]].itertuples(index=False)])], axis=1)
    g = group(df)
    g.to_csv(OUT / f"scores_by_group{suffix}.csv", index=False)
    gu = group(df[df["usable"]])     # chips flagged "not usable" (NoData > 50%) left out
    gu.to_csv(OUT / f"scores_by_group_usable{suffix}.csv", index=False)
    def pooled(frame, by):
        p = frame.groupby(by)[["tp", "fp", "fn"]].sum().reset_index()
        return pd.concat([p, pd.DataFrame([metrics(*x) for x in p[["tp", "fp", "fn"]].itertuples(index=False)])], axis=1)
    pooled(df, ["cond", "model"]).to_csv(OUT / f"scores_by_cond{suffix}.csv", index=False)
    pooled(df, ["model"]).to_csv(OUT / f"scores_all{suffix}.csv", index=False)
    corrected = int(df.drop_duplicates(["area", "chip", "cond"])["label_corrected"].sum())
    if approved is not None:
        print(f"label v3 checked by the team (approved per chip): {len(df.drop_duplicates(['chip', 'cond']))} chip-dates")
    else:
        print("label v3 automatic, not yet checked by a person" if corrected == 0 else f"{corrected} labels corrected by hand")
    pd.set_option("display.width", 200)
    print("by area and condition:"); print(g.round(3).to_string(index=False))
    print("by condition:"); print(pooled(df, ["cond", "model"]).round(3).to_string(index=False))
    print("all chips:"); print(pooled(df, ["model"]).round(3).to_string(index=False))
    print("usable chips only (NoData <= 50%):"); print(gu.round(3).to_string(index=False))


if __name__ == "__main__":
    main()
