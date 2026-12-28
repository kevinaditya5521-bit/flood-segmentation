"""Write the report data (data.json) and one ready-to-paste user prompt per case for SAP AI Launchpad.

    python scripts/make_report_prompts.py
"""
import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from src import flood_report as fr  # noqa: E402


def write(root: Path = fr.ROOT) -> list[str]:
    cases = fr.all_cases()
    out = root / "siap_tempel"
    out.mkdir(parents=True, exist_ok=True)
    system, _ = fr.prompts(next(iter(cases.values())))
    (out / "0_system.txt").write_text(system + "\n", encoding="utf-8", newline="\n")
    for name, f in cases.items():
        (out / f"{name}.txt").write_text(fr.prompts(f)[1] + "\n", encoding="utf-8", newline="\n")
    data = {e: {**fr.facts(e), "context": {k: fr.EVENTS[e][k] for k in ("context", "source")}} for e in fr.EVENTS}
    (root / "data.json").write_text(json.dumps(data, indent=1, ensure_ascii=False) + "\n", encoding="utf-8", newline="\n")
    return list(cases)


if __name__ == "__main__":
    print("\n".join(write()))
