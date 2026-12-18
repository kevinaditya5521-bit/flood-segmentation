"""The website's "Does more data help?" summary, read from the saved results (nothing is recomputed).

    python -m app.build_summary            # -> app/static/assets/more_data_summary.json

Sources: outputs/regions/<name>/web.json (the six "Test a new area" runs: CNN, logistic regression and the
ensemble of the main model) and outputs/susceptibility_experiments/results_*.json (models trained on more
areas, with and without rice-field labels, and on Cirebon's own January flood).
"""

from __future__ import annotations

import json
from pathlib import Path

from app.build_assets import ASSETS

REPO = Path(__file__).resolve().parents[1]
REGIONS = REPO / "outputs" / "regions"
EXP = REPO / "outputs" / "susceptibility_experiments"

SIX = [("demak_2024", "Demak wave 2 · 28 Mar"), ("demak_2024_16mar", "Demak wave 2 · 16 Mar"),
       ("cirebon", "Cirebon · Jan 2025"), ("cirebon_2025_12", "Cirebon · Dec 2025"),
       ("karawang", "Karawang · Feb 2021"), ("pekalongan", "Pekalongan · Feb 2021")]
# (results file, test label, training folder, training label): place tests that add a second area to Demak w1
MORE_AREAS = [("results_cirebon_A1", "Cirebon · Jan 2025", "train_demak_w1+karawang", "Demak w1 + Karawang"),
              ("results_karawang_AC", "Karawang · Feb 2021", "train_demak_w1+cirebon", "Demak w1 + Cirebon"),
              ("results_pekalongan_B", "Pekalongan · Feb 2021", "train_demak_w1+cirebon", "Demak w1 + Cirebon"),
              ("results_pekalongan_B", "Pekalongan · Feb 2021", "train_demak_w1+karawang", "Demak w1 + Karawang")]
THREE_AREAS = [("results_pekalongan_B", "Pekalongan · Feb 2021"), ("results_demak_2024_D3", "Demak wave 2 · 28 Mar")]


def _auc(rows: list[dict], model: str, kind: str) -> float:
    for r in rows:
        if r["model"] == model and r["kind"] == kind:
            return float(r["auc"])
    raise KeyError(f"no {model}/{kind} row")


def build_summary(regions: Path = REGIONS, exp: Path = EXP) -> dict:
    six = []
    for name, label in SIX:
        s = json.loads((regions / name / "web.json").read_text(encoding="utf-8"))["scores"]
        six.append({"test": label, **{k: float(s[k]["auc"]) for k in ("cnn", "logreg", "ensemble")}})
    rows = lambda f: json.loads((exp / f"{f}.json").read_text(encoding="utf-8"))["rows"]  # noqa: E731
    more = []
    for f, test, folder, train in MORE_AREAS:
        r = rows(f)
        more.append({"test": test, "train": train, "cnn_main": _auc(r, "main", "cnn"), "cnn_more": _auc(r, folder, "cnn"),
                     "lr_main": _auc(r, "main", "logreg"), "lr_more": _auc(r, folder, "logreg")})
    three = []
    for f, test in THREE_AREAS:
        r = rows(f)
        three.append({"test": test, "cnn_main": _auc(r, "main", "cnn"), "cnn_three": _auc(r, "train_demak_w1+cirebon+karawang", "cnn"),
                      "lr_main": _auc(r, "main", "logreg"), "lr_three": _auc(r, "train_demak_w1+cirebon+karawang", "logreg")})
    cdec = json.loads((exp / "results_cirebon_to_cirebon_2025_12.json").read_text(encoding="utf-8"))
    local = {"cnn_main_new": float(cdec["main"]["subsets"]["new"]["cnn"]["auc"]),
             "cnn_local_new": float(cdec["train_cirebon"]["subsets"]["new"]["cnn"]["auc"])}
    kar = rows("results_karawang_AC")
    rice = {"cnn_with_rice": _auc(kar, "train_demak_w1+cirebon", "cnn"),
            "cnn_without_rice": _auc(kar, "train_demak_w1+cirebon_nocrop", "cnn"), "cnn_main": _auc(kar, "main", "cnn")}
    return {"six": six, "more_areas": more, "three_areas": three, "local_history": local, "rice_labels": rice,
            "improved_place_tests": sum(m["cnn_more"] > m["cnn_main"] for m in more), "place_tests": len(more)}


def main() -> None:
    out = build_summary()
    (ASSETS / "more_data_summary.json").write_text(json.dumps(out, indent=1), encoding="utf-8")
    print(json.dumps(out, indent=1))


if __name__ == "__main__":
    main()
