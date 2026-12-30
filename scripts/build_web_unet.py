"""Website data for the new radar models: scores, chips, case studies and "Real floods" cards.

    python scripts/run_case_study.py --event demak_2024 --s1-exp unet_radar --s2-from outputs/indonesia/demak_2024
        (the same for kalsel_2021, kalteng_2021 and kalbar_2021: masks and km2 in outputs/web_unet/<event>/)
    python scripts/build_web_unet.py

Runs no model. Unlike app.build_assets it leaves the flood-potential maps and their scores alone: those models were
trained and scored with flood maps of the first U-Net (E1) and are not retrained.
"""

from __future__ import annotations

import json
import sys
from pathlib import Path

import pandas as pd

REPO = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(REPO), str(REPO / "scripts")]

from app.build_assets import ASSETS, EVENTS, _write_json, build_event, build_results  # noqa: E402
from app.build_region_case import CIREBON_CASE, build_region_case  # noqa: E402
from src.radar_model import MODELS  # noqa: E402

UNET = REPO / "outputs" / "web_unet"
KEEP = ("susceptibility", "transfer")          # flood potential: not rebuilt


def iou(c) -> float | None:
    tp, fp, fn = (int(x) for x in c)
    return tp / (tp + fp + fn) if tp + fp + fn else None


def pooled(per_chip: dict, ids) -> dict:
    ids = list(ids)
    return {"n_chips": len(ids), "iou": iou([sum(per_chip[i][k] for i in ids) for k in range(3)])}


def chips() -> None:
    tests = json.loads((REPO / "outputs" / "radar_optimal" / "final_test.json").read_text(encoding="utf-8"))["experiments"]
    per = {exp: tests[m["tag"]]["per_chip"] for exp, m in MODELS.items()}
    ours = json.loads((ASSETS / "chips.json").read_text(encoding="utf-8"))
    unseen = json.loads((ASSETS / "unseen_chips.json").read_text(encoding="utf-8"))
    for c in ours + unseen["chips"]:
        c["iou"] |= {exp: iou(p[c["id"]]) for exp, p in per.items()}
    p = per["unet_radar"]
    by = {g: [c["id"] for c in unseen["chips"] if g in ("all", c["group"])] for g in ("all", "bolivia", "leftover")}
    unseen["groups"] = {"All": pooled(p, by["all"]), "Bolivia": pooled(p, by["bolivia"]),
                        "Leftover": pooled(p, by["leftover"]), "Test": pooled(p, [c["id"] for c in ours])}
    _write_json(ASSETS / "chips.json", ours)
    _write_json(ASSETS / "unseen_chips.json", unseen)
    print({k: round(v["iou"], 3) for k, v in unseen["groups"].items()})


def events() -> None:
    for name in EVENTS:
        old = json.loads((ASSETS / f"{name}.json").read_text(encoding="utf-8"))
        ev = build_event(name, UNET / name, REPO / "data" / "indonesia" / name, REPO / "docs" / "case_study", ASSETS)
        if ev is None:
            raise SystemExit(f"{name}: run scripts/run_case_study.py --event {name} --s1-exp unet_radar first")
        # a date whose radar scene is not on this computer only has an E1 map: leave it out, never mix two models
        ev["phases"] = [r["phase"] for r in ev["water_table"]]
        for k in ("layers", "optical"):
            ev[k] = [x for x in ev[k] if x["phase"] in ev["phases"]]
        ev["missing_inputs"] = []
        new = {k: ev.get(k) for k in old if k not in KEEP}
        _write_json(ASSETS / f"{name}.json", new | {k: old[k] for k in KEEP if k in old})
        km2 = [{r["phase"]: r["new_vs_before_km2"] for r in d["water_table"]} for d in (old, new)]
        rows = pd.DataFrame({"phase": list(km2[0]), "was": list(km2[0].values()), "now": [km2[1].get(p) for p in km2[0]]})
        print(name, "new water against the first date, km2\n", rows.round(1).to_string(index=False))
        for a, b in zip(old["changes"], new["changes"]):
            print("  ", a["id"], *(round(x["areas_km2"]["new flood water"], 1) for x in (a, b)))


def main() -> None:
    res = build_results(REPO / "outputs" / "results.csv")
    # results.csv on this computer has no thresholding baselines: keep the published ones
    res["baselines"] = res["baselines"] or json.loads((ASSETS / "results.json").read_text(encoding="utf-8"))["baselines"]
    _write_json(ASSETS / "results.json", res)
    chips()
    events()
    build_region_case(CIREBON_CASE, None, masks_dir=UNET / "cirebon_2025")
    import make_whole_area_views
    make_whole_area_views.main()


if __name__ == "__main__":
    main()
