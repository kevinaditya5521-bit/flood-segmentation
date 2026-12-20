"""Read single files from the MMFlood zip on Zenodo with HTTP range requests (no 11.3 GB download).

    python scripts/mmflood_fetch.py index               # -> data/mmflood/zip_index.json, activations.json
    python scripts/mmflood_fetch.py get <name> [...]    # -> data/mmflood/<same path inside the zip>

The zip uses Deflate64 (method 9), which Python's zipfile cannot read, so each member's raw bytes are fetched
with a range request and inflated with the inflate64 package. Stored members (method 0) are copied as they are.
"""

from __future__ import annotations

import json
import struct
import sys
import urllib.request
from pathlib import Path

URL = "https://zenodo.org/records/6534637/files/mmflood.zip?download=1"
OUT = Path(__file__).resolve().parents[1] / "data" / "mmflood"


def get_range(a: int, b: int) -> bytes:
    req = urllib.request.Request(URL, headers={"Range": f"bytes={a}-{b}", "User-Agent": "flood-segmentation-research"})
    with urllib.request.urlopen(req, timeout=120) as r:
        if r.status != 206:
            raise RuntimeError(f"range request refused (HTTP {r.status})")
        return r.read()


def index() -> list[dict]:
    from remotezip import RemoteZip
    with RemoteZip(URL) as z:
        rows = [{"name": i.filename, "size": i.file_size, "csize": i.compress_size, "method": i.compress_type,
                 "offset": i.header_offset} for i in z.infolist()]
    OUT.mkdir(parents=True, exist_ok=True)
    (OUT / "zip_index.json").write_text(json.dumps(rows), encoding="utf-8")
    return rows


def fetch(row: dict) -> Path:
    head = get_range(row["offset"], row["offset"] + 29)
    sig, *_ = struct.unpack("<I", head[:4])
    if sig != 0x04034B50:
        raise RuntimeError(f"{row['name']}: bad local header")
    n_name, n_extra = struct.unpack("<HH", head[26:30])
    start = row["offset"] + 30 + n_name + n_extra
    raw = get_range(start, start + row["csize"] - 1)
    if row["method"] == 0:
        data = raw
    elif row["method"] == 9:
        import inflate64
        data = inflate64.Inflater().inflate(raw)
    else:
        raise RuntimeError(f"{row['name']}: compression method {row['method']} not handled")
    if len(data) != row["size"]:
        raise RuntimeError(f"{row['name']}: got {len(data)} bytes, expected {row['size']}")
    dest = OUT / row["name"]
    dest.parent.mkdir(parents=True, exist_ok=True)
    dest.write_bytes(data)
    return dest


def main() -> None:
    cmd = sys.argv[1] if len(sys.argv) > 1 else "index"
    if cmd == "index":
        rows = index()
        act = next(r for r in rows if r["name"] == "activations.json")
        print("members:", len(rows), "->", fetch(act))
        return
    rows = {r["name"]: r for r in json.loads((OUT / "zip_index.json").read_text(encoding="utf-8"))}
    for name in sys.argv[2:]:
        p = fetch(rows[name])
        print(f"{name}: {p.stat().st_size / 1e6:.1f} MB")


if __name__ == "__main__":
    main()
