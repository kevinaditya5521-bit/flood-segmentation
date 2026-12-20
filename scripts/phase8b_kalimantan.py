"""Phase 8b: the combined 8-area Java model on the three Kalimantan floods (cross-island final test).

No retraining and no new settings: the saved model in outputs/susceptibility_experiments/train_all_regions/ (CNN 3 seeds,
logistic regression, MLP 3 seeds, terrain only) is applied with its own stored standardization (the 8 training
areas' mean / std and clip ranges). Kalimantan is used for nothing but scoring.

Labels are the existing E1 flood maps with the Phase 7c/7d rule (src.susceptibility.event_case: new water against
the event's baseline pass, JRC permanent water removed). Scored on all valid cells ("standard") and on lowland cells
(HAND <= 15 m). The website's Demak w1 model (outputs/susceptibility_model/, terrain only) is scored the same way.

    python scripts/phase8b_kalimantan.py   -> outputs/susceptibility_experiments/kalimantan_combined.json
"""

from __future__ import annotations

import json
import sys
from pathlib import Path

import numpy as np
import torch

REPO = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO))

from src import multi_region as mr  # noqa: E402
from src.susceptibility import MODEL_DIR, event_case, load_saved_model  # noqa: E402

EVENTS = ("kalsel_2021", "kalteng_2021", "kalbar_2021")
OUT = REPO / "outputs" / "susceptibility_experiments" / "kalimantan_combined.json"


def missing_inputs(event: str) -> list[str]:
    d = REPO / "data" / "indonesia" / event
    need = [d / f"{event}_terrain30m.tif", d / f"{event}_jrc.tif"]
    return [p.name for p in need if not p.exists()]


def case_for(event: str) -> dict:
    c = event_case(event)
    wave = next(iter(c["labels"]))                 # each Kalimantan event has one flood wave
    return {"name": event, "wave": wave, "features": c["features"], "names": c["names"], "valid": c["valid"],
            "y": c["labels"][wave]}


def combined_models(device):
    d = mr.OUT / "train_all_regions"
    b = load_saved_model(d, device)
    meta = b["meta"]
    mlps = []
    for s in mr.SEEDS:
        m = mr.make_model("mlp", len(meta["features"]))
        m.load_state_dict(torch.load(d / f"mlp_seed{s}.pt", map_location=device))
        mlps.append(m.to(device).eval())
    setup = {"names": meta["features"], "mean": np.asarray(meta["mean"], np.float32),
             "std": np.asarray(meta["std"], np.float32), "clip": {k: tuple(v) for k, v in meta["clip_ranges"].items()}}
    return b, mlps, setup


def score_all(maps: dict, c: dict) -> dict:
    low = mr.lowland_mask(c)
    return {k: {"standard": mr.scores(m, c["y"], c["valid"]), "lowland": mr.scores(m, c["y"], low)}
            for k, m in maps.items()}


def main() -> None:
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    b, mlps, setup = combined_models(device)
    res = {"model": "train_all_regions", "train_regions": b["meta"].get("train_regions"),
           "standardization": "stored statistics of the 8 training areas", "lowland_hand_m": mr.LOWLAND_HAND,
           "demak_w1_model": str(MODEL_DIR.relative_to(REPO)), "events": {}, "skipped": {}}
    for ev in EVENTS:
        miss = missing_inputs(ev)
        if miss:
            res["skipped"][ev] = f"missing {', '.join(miss)}"
            print(f"skip {ev}: missing {miss}")
            continue
        c = case_for(ev)
        setup["feat_idx"] = [c["names"].index(k) for k in setup["names"]]
        combined = mr.predict_maps({"cnn": b["cnn"], "logreg": [b["logreg"]], "mlp": mlps}, c, setup, device)
        demak = mr.main_model_maps(c, device)
        e = {"wave": c["wave"], "flooded_cells": int((c["y"] == 1).sum()), "valid_cells": int(c["valid"].sum()),
             "combined": score_all(combined, c), "demak_w1": score_all(demak, c)}
        res["events"][ev] = e
        print(ev, "combined", {k: round(v["standard"]["auc"], 3) for k, v in e["combined"].items()},
              "| demak_w1", {k: round(v["standard"]["auc"], 3) for k, v in e["demak_w1"].items()}, flush=True)
    OUT.write_text(json.dumps(res, indent=1, default=float), encoding="utf-8")
    print("wrote", OUT)


if __name__ == "__main__":
    main()
