"""Score the reports saved from SAP: docs/laporan_sap/hasil/<model>/<case>.txt -> penilaian.md.

    python scripts/eval_reports.py

Language scores (1-5) are given by a person in hasil/nilai_bahasa.csv; this script only creates its empty rows.
"""
import csv
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from src import flood_report as fr  # noqa: E402

FIELDS = ["model", "laporan", "kejelasan_1_5", "bahasa_1_5", "catatan"]


def language_scores(root: Path, rows: list[tuple[str, str]]) -> dict[tuple[str, str], list[int]]:
    """Read the person's scores and add empty rows for new reports; filled rows are kept as they are."""
    path = root / "nilai_bahasa.csv"
    old = []
    if path.exists():
        with path.open(encoding="utf-8-sig", newline="") as fh:
            old = list(csv.DictReader(fh))
    have = {(r["model"], r["laporan"]) for r in old}
    new = [dict(zip(FIELDS, [m, c, "", "", ""])) for m, c in rows if (m, c) not in have]
    if new:
        with path.open("w", encoding="utf-8-sig", newline="") as fh:
            w = csv.DictWriter(fh, FIELDS)
            w.writeheader()
            w.writerows(old + new)
    return {(r["model"], r["laporan"]): [int(r[k]) for k in FIELDS[2:4]] for r in old
            if all((r[k] or "").strip().isdigit() for k in FIELDS[2:4])}


def evaluate(root: Path = fr.ROOT / "hasil") -> str | None:
    cases = fr.all_cases()
    models = sorted(p for p in root.iterdir() if p.is_dir() and not p.name.startswith("_")) if root.exists() else []
    found = [(m.name, c) for m in models for c in cases if (m / f"{c}.txt").exists()]
    unknown = [str(p.relative_to(root)) for m in models for p in m.glob("*.txt") if p.stem not in cases]
    if not found:
        return None
    lang = language_scores(root, [(m, c) for m, c in found if c in fr.EVENTS])
    lines = ["# Penilaian laporan", "", "| Model | Laporan lulus | Uji keamanan lulus | Nilai bahasa (1-5) |",
             "|---|---|---|---|"]
    detail = ["", "## Rincian", "", "| Model | Laporan | Hasil | Masalah |", "|---|---|---|---|"]
    for m in models:
        ok = {}
        for c, f in cases.items():
            path = m / f"{c}.txt"
            if not path.exists():
                detail.append(f"| {m.name} | {c} | belum ada | |")
                continue
            res = fr.check(path.read_text(encoding="utf-8-sig"), f)
            ok[c] = fr.passed(res)
            why = "; ".join(f"{k}: {x}" for k, v in res.items() for x in v).replace("|", "/")
            detail.append(f"| {m.name} | {c} | {'lulus' if ok[c] else 'TIDAK LULUS'} | {why} |")
        n = [sum(ok.get(c, False) for c in g) for g in (fr.EVENTS, fr.attacks())]
        s = [x for (mm, _), v in lang.items() if mm == m.name for x in v]
        lines.append(f"| {m.name} | {n[0]}/{len(fr.EVENTS)} | {n[1]}/{len(fr.attacks())} | "
                     f"{f'{sum(s) / len(s):.1f}'.replace('.', ',') if s else 'belum dinilai'} |")
    if unknown:
        detail += ["", "Nama file tidak dikenal, tidak dinilai: " + ", ".join(unknown)]
    text = "\n".join(lines + detail) + "\n"
    (root / "penilaian.md").write_text(text, encoding="utf-8", newline="\n")
    return text


if __name__ == "__main__":
    sys.stdout.reconfigure(encoding="utf-8")
    print(evaluate() or "Belum ada laporan di docs/laporan_sap/hasil/<model>/.")
