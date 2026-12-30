"""Phase 19: final check of the new radar models on Kuro Siwo (NeurIPS 2024, CC BY 4.0). No training.

    python scripts/phase19_kurosiwo.py plan     # event list and tiles from the index -> configs/tiers/kurosiwo.json
    python scripts/phase19_kurosiwo.py fetch    # only those tiles, with range requests -> data/kurosiwo/*.npz
    python scripts/phase19_kurosiwo.py speckle  # the same with speckle put back (see run)
    python scripts/phase19_kurosiwo.py run      # -> outputs/radar_optimal/kurosiwo*.csv and figures

Rules, committed before any score:
- every event is used, except those that match a flood in Sen1Floods11 (training data) or in the 26 MMFlood events
  (they chose the model): same EMSR code, or within 45 days and 3 degrees; and events with under 2 km² of flood;
- one window of up to 6 x 6 neighbouring tiles per event (same area, same image): the one with the most flood;
- the target is all water (permanent + flood), which is what the models are trained for;
- the tiles are in Web Mercator, so away from the equator a pixel is smaller than 10 m on the ground: the radar is
  averaged to 10 m before the models see it, and the prediction goes back to the label grid (nearest);
- the U-Net chosen in Phase 18 stays the chosen model whatever comes out; the others are scored for comparison.
"""

from __future__ import annotations

import gzip
import io
import json
import math
import pickle
import sys
import tarfile
import time
import urllib.request
from collections import defaultdict
from concurrent.futures import ThreadPoolExecutor
from datetime import datetime
from pathlib import Path

import numpy as np

REPO = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(REPO), str(REPO / "scripts")]
D = REPO / "data" / "kurosiwo"
LIST = REPO / "configs" / "tiers" / "kurosiwo.json"
INDEX = "https://raw.githubusercontent.com/Orion-AI-Lab/KuroSiwo/main/pickle/KuroV2_grid_dict_test_0_100.gz"
SHARD = "https://huggingface.co/datasets/orion-ai-lab/Kuro-Siwo-Webdataset/resolve/main/test_GRD/shard-{:05d}.tar"
S1F11 = "https://storage.googleapis.com/sen1floods11/v1.1/Sen1Floods11_Metadata.geojson"
OFFICIAL_TEST = {321, 561, 445, 562, 411, 1111002, 277, 1111007, 205, 1111013}
TILE, STEP, N = 2240, 224, 6            # tile size in Mercator metres and pixels, window size in tiles
PER_SHARD, STRIDE = 6000, 1819136       # samples per shard and usual bytes per sample


class SafeUnpickler(pickle.Unpickler):
    """The index is a plain dict of numbers and text; refuse anything that would import code."""

    def find_class(self, module, name):
        raise pickle.UnpicklingError(f"blocked {module}.{name}")


def http(url: str, rng: tuple[int, int] | None = None) -> bytes:
    head = {"User-Agent": "flood-segmentation-research"}
    if rng:
        head["Range"] = f"bytes={rng[0]}-{rng[1]}"
    for k in range(6):
        try:
            with urllib.request.urlopen(urllib.request.Request(url, headers=head), timeout=90) as r:
                if rng and r.status != 206:
                    raise RuntimeError(f"range request refused (HTTP {r.status})")
                return r.read()
        except Exception:  # noqa: BLE001  (busy server or dropped connection: wait and try again)
            if k == 5:
                raise
            time.sleep(3 * 2 ** k)


def lonlat(x: float, y: float) -> tuple[float, float]:
    r = 6378137.0
    return math.degrees(x / r), math.degrees(2 * math.atan(math.exp(y / r)) - math.pi / 2)


def best_window(tiles: dict[tuple[int, int], float], n: int = N) -> tuple[tuple[int, int], float]:
    """Top-left (col, row) of the n x n window with the largest sum; ties go to the first in sorted order."""
    cand = sorted({(c - i, r - j) for c, r in tiles for i in range(n) for j in range(n)})
    tot = {w: sum(tiles.get((w[0] + i, w[1] + j), 0.0) for i in range(n) for j in range(n)) for w in cand}
    w = max(cand, key=lambda q: tot[q])
    return w, tot[w]


def known_floods() -> list[tuple]:
    """(name, date, lon0, lat0, lon1, lat1) of the floods the models or the choice have already seen."""
    def pts(c):
        return [c] if isinstance(c[0], (int, float)) else [p for x in c for p in pts(x)]
    out = []
    for f in json.loads(http(S1F11))["features"]:
        p = pts(f["geometry"]["coordinates"])
        xs, ys = [q[0] for q in p], [q[1] for q in p]
        day = datetime.strptime(f["properties"]["s1_date"][:10], "%Y/%m/%d")
        out.append((f"Sen1Floods11 {f['properties']['location']}", day, min(xs), min(ys), max(xs), max(ys)))
    act = json.loads((REPO / "data/mmflood/activations.json").read_text(encoding="utf-8"))
    for ev in json.loads((REPO / "configs/tiers/mmflood26.json").read_text(encoding="utf-8"))["events"]:
        a = act[ev["emsr"]]
        out.append((f"MMFlood {ev['emsr']}", datetime.fromisoformat(a["start"][:10]), a["lon"], a["lat"], a["lon"], a["lat"]))
    return out


def plan() -> None:
    import re
    D.mkdir(parents=True, exist_ok=True)
    path = D / "index.gz"
    if not path.exists():
        path.write_bytes(http(INDEX))
    grid = SafeUnpickler(gzip.open(path)).load()
    names = dict(re.findall(r"act_id: (\d+)\s+act_region: (\S+)", http(INDEX.replace(
        "pickle/KuroV2_grid_dict_test_0_100.gz", "catalogue/catalogue.yaml")).decode()))
    groups: dict = defaultdict(lambda: defaultdict(dict))
    for pos, (key, v) in enumerate(grid.items()):
        i = v["info"]
        x, y = map(int, re.match(r"POLYGON \(\((-?\d+) (-?\d+)", i["geom"]).groups())
        groups[i["actid"]][(i["aoiid"], i["sources"]["MS1"]["source_date"], x % TILE, y % TILE)][(x // TILE, -(y // TILE))] = \
            (pos, key, i["pflood"], i["pwater"], x, y, v["clz_name"])
    known, used, out = known_floods(), [], {}
    for act, areas in sorted(groups.items()):
        best = None
        for area, tiles in sorted(areas.items()):
            w, s = best_window({k: t[2] for k, t in tiles.items()})
            if best is None or s > best[0]:
                best = (s, area, w, tiles)
        s, area, w, tiles = best
        mine = [(c - w[0], r - w[1], *tiles[(c, r)]) for c, r in sorted(tiles) if 0 <= c - w[0] < N and 0 <= r - w[1] < N]
        lon, lat = lonlat(np.mean([t[6] for t in mine]) + TILE / 2, np.mean([t[7] for t in mine]) + TILE / 2)
        km2 = s / 100 * (TILE / 1000 * math.cos(math.radians(lat))) ** 2
        day = datetime.fromisoformat(area[1])
        hit = [n for n, d, x0, y0, x1, y1 in known
               if n == f"MMFlood EMSR{act}" or (abs((d - day).days) <= 45 and x0 - 3 <= lon <= x1 + 3 and y0 - 3 <= lat <= y1 + 3)]
        row = {"act": act, "country": names.get(str(act), "?"), "date": area[1], "lon": round(lon, 2), "lat": round(lat, 2),
               "climate": mine[0][8], "flood_km2": round(km2, 1), "official_test": act in OFFICIAL_TEST}
        if hit or km2 < 2:
            out[str(act)] = {**row, "why": "same flood as " + ", ".join(hit) if hit else "under 2 km2 of flood"}
        else:
            used.append({**row, "tiles": [[c, r, pos, key] for c, r, pos, key, *_ in mine]})
    LIST.write_text(json.dumps({"source": "Kuro Siwo, huggingface.co/datasets/orion-ai-lab/Kuro-Siwo-Webdataset (CC BY 4.0)",
                                "rule": "see scripts/phase19_kurosiwo.py", "excluded": out, "events": used}) + "\n", encoding="utf-8")
    for e in used:
        print("USE ", {k: v for k, v in e.items() if k != "tiles"}, len(e["tiles"]), "tiles")
    for e in out.values():
        print("SKIP", e["act"], e["country"], e["date"], e["flood_km2"], e["why"])
    print(len(used), "events,", sum(len(e["tiles"]) for e in used), "tiles, about",
          round(sum(len(e["tiles"]) for e in used) * 0.81), "MB")


def members(buf: bytes, start: int = 0):
    """(name, offset, data) of the complete files in a piece of a tar that begins at a header."""
    pos = start
    while pos + 512 <= len(buf) and buf[pos + 257:pos + 262] == b"ustar":
        t = tarfile.TarInfo.frombuf(buf[pos:pos + 512], "utf-8", "replace")
        if pos + 512 + t.size > len(buf):
            return
        yield t.name, pos, buf[pos + 512:pos + 512 + t.size]
        pos += 512 + (t.size + 511) // 512 * 512


def sample(pos: int, key: str) -> dict:
    """Flood VV, VH, label and valid mask of one sample. Offsets drift by a few KB, so the header is searched."""
    url, k = SHARD.format(pos // PER_SHARD), pos % PER_SHARD
    est = k * STRIDE
    a = http(url, (est, est + 460_000))
    for off in range(0, len(a) - 512, 512):
        if a[off + 257:off + 262] == b"ustar" and b".flood_vv.npy" in a[off:off + 100]:
            break
    else:
        raise RuntimeError(f"no sample header near {url} {k}")
    if off + 2 * (512 + 201216) > len(a):                   # the drift cut the second array: read again from the header
        a, est, off = http(url, (est + off, est + off + 404_000)), est + off, 0
    got = {n.split(".", 1)[1]: d for n, _, d in members(a, off)}
    at = est + off + 7 * (512 + 201216)                     # the seven arrays before info.json
    got.update({n.split(".", 1)[1]: d for n, _, d in members(http(url, (at, at + 408_000)))})
    if json.loads(got["info.json"])["grid_id"].replace("-", "") != key:
        raise RuntimeError(f"sample {pos} is not tile {key}")
    return {q: np.load(io.BytesIO(got[f"{q}.npy"]), allow_pickle=False)[0] for q in ("flood_vv", "flood_vh", "mask", "valid_mask")}


def events() -> list[dict]:
    return json.loads(LIST.read_text(encoding="utf-8"))["events"]


def get_all() -> None:
    for ev in events():
        dest = D / f"{ev['act']}.npz"
        if dest.exists():
            continue
        s1, y = np.full((2, N * STEP, N * STEP), np.nan, np.float32), np.full((N * STEP, N * STEP), 255, np.uint8)
        with ThreadPoolExecutor(8) as ex:
            for (c, r, *_), t in zip(ev["tiles"], ex.map(lambda q: sample(q[2], q[3]), ev["tiles"])):
                w = np.s_[r * STEP:(r + 1) * STEP, c * STEP:(c + 1) * STEP]
                x = np.stack([t["flood_vv"], t["flood_vh"]])
                ok = np.isfinite(x).all(axis=0) & (x > 0).all(axis=0) & (t["valid_mask"] == 1)
                s1[(slice(None), *w)] = np.where(ok, x, np.nan)
                y[w] = np.where(ok & np.isin(t["mask"], (0, 1, 2)), t["mask"], 255).astype(np.uint8)
        np.savez_compressed(dest, s1=s1, y=y)
        print(ev["act"], ev["country"], f"flood {np.mean(y == 2):.3f} permanent {np.mean(y == 1):.3f} no data {np.mean(y == 255):.3f}", flush=True)


def resize(a: np.ndarray, shape: tuple[int, int], how: str) -> np.ndarray:
    from rasterio.transform import from_bounds
    from rasterio.warp import Resampling, reproject
    a = np.atleast_3d(a.T).T if a.ndim == 2 else a
    out = np.full((len(a), *shape), np.nan, np.float32)
    box = (0, 0, 1000, 1000)
    reproject(a.astype(np.float32), out, src_transform=from_bounds(*box, a.shape[2], a.shape[1]), dst_transform=from_bounds(*box, shape[1], shape[0]),
              src_crs="EPSG:3857", dst_crs="EPSG:3857", src_nodata=np.nan, dst_nodata=np.nan, resampling=Resampling[how])
    return out


def run(looks: float | None = None, db_of: dict | None = None, name: str = "kurosiwo") -> None:
    """looks: put speckle back (gamma noise with that many looks). Added after the first run, because Kuro Siwo is
    speckle-filtered while Sen1Floods11 and the Earth Engine images are not, and E1 calls smooth land water.
    db_of: other radar images (dB, on the same 10 m grid) by event; events not in it are left out (Phase 20)."""
    import pandas as pd
    from rasterio.transform import from_origin

    import phase10_mmflood as mm
    from phase18_mmflood26 import NEW, f1, load_model
    from phase17_radar_model import new_mask
    from src import region as rg
    from src.baselines import otsu_from_vh
    from src.predict import load_runs

    new = {k: load_model(t) for k, t in NEW.items()}
    e1 = load_runs([REPO / "outputs" / f"e1_unet_s1_s{s}" for s in (42, 0, 1)], None)
    rows = []
    for ev in events():
        if db_of is not None and ev["act"] not in db_of:
            continue
        t0, z = time.time(), np.load(D / f"{ev['act']}.npz")
        s1, y = z["s1"], z["y"]
        cos = math.cos(math.radians(ev["lat"]))
        shape = (round(s1.shape[1] * cos), round(s1.shape[2] * cos))
        lin = resize(s1, shape, "average")
        if looks:
            lin = lin * np.random.default_rng(ev["act"]).gamma(looks, 1 / looks, lin.shape).astype(np.float32)
        db = mm.to_db(lin) if db_of is None else db_of[ev["act"]]
        assert db.shape[1:] == shape
        prof = {"driver": "GTiff", "height": shape[0], "width": shape[1], "crs": "EPSG:3857", "transform": from_origin(0, 0, 10, 10)}
        path = D / f"{ev['act']}_db.tif"
        mm.write_db(db, prof, path)
        preds = {"Otsu": otsu_from_vh(db[1]), "E1 (old U-Net)": rg.water_mask(e1, path)}
        path.unlink()
        preds.update({k: new_mask(nets, thr, db) for k, (nets, thr) in new.items()})
        truth, valid = np.isin(y, (1, 2)).astype(np.uint8), y != 255
        valid &= resize(np.isfinite(db).all(axis=0).astype(np.float32), y.shape, "nearest")[0] == 1
        for k, p in preds.items():
            preds[k] = p = resize((p == 1).astype(np.float32), y.shape, "nearest")[0]
            a, fl = mm.score(p, truth, valid), (y == 2) & valid
            rows.append({k2: ev[k2] for k2 in ("act", "country", "date", "climate", "official_test")} | {
                "model": k, "iou": a["iou"], "f1": f1(a["precision"], a["recall"]), "precision": a["precision"] or 0.0, "recall": a["recall"],
                "flood_recall": float((p[fl] == 1).mean()), "tp": a["tp"], "fp": a["fp"], "fn": a["fn"],
                "label_km2": float((truth[valid] == 1).sum() * 1e-4 * cos ** 2), "pred_km2": float(((p == 1) & valid).sum() * 1e-4 * cos ** 2)})
        vh = np.where(np.isfinite(s1[1]), 10 * np.log10(np.where(s1[1] > 0, s1[1], 1)), np.nan)
        if not looks and db_of is None:
            mm.figure(f"{ev['act']} ({ev['country']})", vh, preds["U-Net (new)"], truth, (y == 1).astype(np.uint8), valid,
                      REPO / "outputs/figures/kurosiwo" / f"{ev['act']}_{ev['country']}.png", title="U-Net (new) prediction (blue = water)",
                      label="Expert label (blue = water)")
        print(ev["act"], ev["country"], {r["model"]: round(r["iou"], 3) for r in rows[-len(preds):]}, f"{time.time() - t0:.0f} s", flush=True)
    df = pd.DataFrame(rows)
    name = "kurosiwo_speckle" if looks else name
    df.to_csv(REPO / f"outputs/radar_optimal/{name}.csv", index=False)
    summary(df).to_csv(REPO / f"outputs/radar_optimal/{name}_summary.csv", index=False)
    print(summary(df).round(3).to_string(index=False))


def summary(df, ours: str = "U-Net (new)"):
    """Mean over events, bootstrap over events, and `ours` minus each model on the same events."""
    import pandas as pd
    t = df.pivot(index="act", columns="model", values="iou")
    i = np.random.default_rng(0).integers(len(t), size=(5000, len(t)))
    out = []
    for m in t.columns:
        d, x, gap = df[df["model"] == m], t[m].to_numpy(), (t[ours] - t[m]).to_numpy()
        ci, dci = (np.percentile(v[i].mean(1), [2.5, 97.5]) for v in (x, gap))
        tp, fp, fn = d[["tp", "fp", "fn"]].sum()
        out.append({"model": m, "events": len(d), "iou": x.mean(), "lo": ci[0], "hi": ci[1], "f1": d["f1"].mean(), "precision": d["precision"].mean(),
                    "recall": d["recall"].mean(), "flood_recall": d["flood_recall"].mean(), "median_iou": np.median(x), "pooled_iou": tp / (tp + fp + fn),
                    "iou_official10": d.loc[d["official_test"], "iou"].mean(), "iou_tropical": d.loc[d["climate"] == "Tropical", "iou"].mean(),
                    "ours_minus": gap.mean(), "ours_minus_lo": dci[0], "ours_minus_hi": dci[1], "ours_wins": int((gap > 0).sum())})
    return pd.DataFrame(out).sort_values("iou", ascending=False)


if __name__ == "__main__":
    {"plan": plan, "fetch": get_all, "run": run, "speckle": lambda: run(4.4)}[sys.argv[1]]()
