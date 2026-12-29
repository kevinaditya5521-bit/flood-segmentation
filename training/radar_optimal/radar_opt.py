"""Radar-only water detection, tuned step by step (Sen1Floods11). One file, runs on Kaggle or on a laptop.

    python radar_opt.py prep      # download the chips and pack them into .npy files
    python radar_opt.py search    # add the techniques one by one, keep what raises the VALIDATION IoU
    python radar_opt.py final     # 3-seed ensemble + flips, threshold from validation, test opened once;
                                  # also writes the metrics of every experiment to hasil_percobaan.csv
    python radar_opt.py smoke     # a few minutes on very little data, to see that everything works

No leakage: training uses the official train split only, minus the 45 "never seen" chips. The search reads only
the validation chips. Weak chips that overlap any validation/test chip on the ground, and all Bolivia ones, are dropped.
Finished runs are skipped, so a stopped search continues where it was.
"""

import argparse
import copy
import csv
import hashlib
import io
import json
import random
import time
import urllib.request
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F

BASE = "https://storage.googleapis.com/sen1floods11/v1.1"
HAND, WEAK = f"{BASE}/data/flood_events/HandLabeled", f"{BASE}/data/flood_events/WeaklyLabeled"
WEIGHTS = ("https://huggingface.co/torchgeo/resnet50_sentinel1_all_moco/resolve/"
           "78659dc90b7b27c97bd381380f8dcbb834c64359/resnet50_sentinel1_all_moco-906e4356.pth")
WEIGHTS_SHA = "906e4356da0ff06ce0388cba50dd4f310ba6abbee706c5303c129d8aead98082"
MEAN, STD = (-12.59, -20.26), (5.26, 5.91)      # VV, VH in dB: what the Sentinel-1 encoder was trained with
CLIP = (-50.0, 10.0)
SIZE, CROP = 512, 256

UNSEEN30 = (
    "Ghana_187318 Ghana_597288 Ghana_866994 India_1068117 India_500266 India_652725 "
    "Mekong_342411 Mekong_596495 Mekong_922373 Nigeria_22088 Nigeria_31096 Nigeria_439488 "
    "Pakistan_211386 Pakistan_336228 Pakistan_760290 Paraguay_153941 Paraguay_191503 Paraguay_36015 "
    "Somalia_256539 Somalia_60129 Somalia_94102 Spain_337094 Spain_4915752 Spain_7370579 "
    "Sri-Lanka_14484 Sri-Lanka_551926 Sri-Lanka_63307 USA_430764 USA_595451 USA_655230"
).split()
TEST30 = (
    "Ghana_167233 Ghana_359826 Ghana_53713 Ghana_83483 Ghana_97059 India_399883 "
    "India_747992 Mekong_333434 Mekong_382276 Mekong_424793 Nigeria_225131 Nigeria_417184 "
    "Nigeria_812045 Pakistan_528249 Pakistan_664885 Pakistan_849790 Paraguay_271769 Paraguay_280900 "
    "Paraguay_59731 Paraguay_683296 Paraguay_80102 Paraguay_913449 Somalia_699062 Spain_6860600 "
    "Sri-Lanka_1049830 USA_504150 USA_519181 USA_66511 USA_670826 USA_905409"
).split()   # the project's own test chips (all in the official test split)

# Start point: stable recipe (Sentinel-1 encoder, low encoder rate, warm-up, EMA)
START = {"arch": "unet", "aug": "flip", "loss": "bce_dice", "weak": False}
STEPS = [
    ("aug", {"radar_aug": {"aug": "radar"}}),
    ("loss", {"focal_tversky": {"loss": "focal_tversky"}, "lovasz": {"loss": "lovasz"}}),
    ("weak", {"weak_pretrain": {"weak": True}}),
    ("arch", {"deeplabv3plus": {"arch": "deeplabv3plus"}, "unetplusplus": {"arch": "unetplusplus"},
              "segformer": {"arch": "segformer"}}),
]
MIN_GAIN = 0.003      # mean validation IoU over the seeds must rise by at least this much
FULL = {"seeds": [0, 1, 2], "epochs": 40, "iters": 60, "batch": 16, "weak_epochs": 12, "weak_iters": 250,
        "weak_per_country": 400, "limit": None}
SMOKE = {"seeds": [0], "epochs": 2, "iters": 6, "batch": 4, "weak_epochs": 1, "weak_iters": 6,
         "weak_per_country": 1, "limit": 6}
DEV = torch.device("cuda" if torch.cuda.is_available() else "cpu")


# --------------------------------------------------------------------------- data

def get(url: str, tries: int = 4) -> bytes:
    for k in range(tries):
        try:
            with urllib.request.urlopen(url, timeout=90) as r:
                return r.read()
        except Exception:
            if k == tries - 1:
                raise
            time.sleep(2 * (k + 1))


def read_tif(raw: bytes):
    from rasterio.io import MemoryFile
    with MemoryFile(raw) as mf, mf.open() as ds:
        return ds.read(), tuple(ds.bounds)


def overlaps(a, b, tol: float = 1e-4) -> bool:
    """True if two (left, bottom, right, top) boxes share ground; chips that only touch do not count."""
    return min(a[2], b[2]) - max(a[0], b[0]) > tol and min(a[3], b[3]) - max(a[1], b[1]) > tol


def hand_split(name: str) -> list[str]:
    rows = csv.reader(io.StringIO(get(f"{BASE}/splits/flood_handlabeled/flood_{name}_data.csv").decode()))
    return sorted({r[0].split("_S1Hand")[0] for r in rows if r and "_S1Hand" in r[0]})


def make_groups(official: dict[str, list[str]]) -> dict[str, list[str]]:
    """train/valid leave out the 'never seen' chips; test groups are only read by `final`."""
    unseen = set(UNSEEN30) | set(official["bolivia"])
    g = {"train": [c for c in official["train"] if c not in unseen],
         "valid": [c for c in official["valid"] if c not in unseen],
         "test": sorted((set(official["test"]) | unseen))}
    assert not (set(g["train"]) & set(g["valid"])) and not ((set(g["train"]) | set(g["valid"])) & set(g["test"]))
    assert set(TEST30) <= set(g["test"])
    return g


def weak_ids(per_country: int) -> list[str]:
    ids, tok = [], ""
    while True:
        u = ("https://storage.googleapis.com/storage/v1/b/sen1floods11/o?maxResults=1000&fields=items(name),nextPageToken"
             "&prefix=v1.1/data/flood_events/WeaklyLabeled/S2IndexLabelWeak/" + (f"&pageToken={tok}" if tok else ""))
        d = json.loads(get(u))
        ids += [i["name"].split("/")[-1].split("_S2IndexLabelWeak")[0] for i in d.get("items", []) if i["name"].endswith(".tif")]
        tok = d.get("nextPageToken")
        if not tok:
            break
    by = {}
    for c in sorted(set(ids)):
        by.setdefault(c.rsplit("_", 1)[0], []).append(c)
    by.pop("Bolivia", None)
    rng = random.Random(0)
    return sorted(c for k in sorted(by) for c in (by[k] if len(by[k]) <= per_country else rng.sample(by[k], per_country)))


def pack(out: Path, group: str, ids: list[str], weak: bool, keep_out=()) -> list:
    """Download S1 + label and write <group>_x.npy (float16 dB, NaN = no data) and <group>_y.npy (int8, -1 = ignore)."""
    meta = out / f"{group}.json"
    if meta.exists():
        return json.loads(meta.read_text())["bounds"]
    root, s1, lab = (WEAK, "S1Weak", "S2IndexLabelWeak") if weak else (HAND, "S1Hand", "LabelHand")

    def one(cid):
        try:
            y, b = read_tif(get(f"{root}/{lab}/{cid}_{lab}.tif"))
            if any(overlaps(b, k) for k in keep_out):
                return cid, "overlap", None, None
            x, _ = read_tif(get(f"{root}/{s1}/{cid}_{s1}.tif"))
        except Exception as e:
            if weak:                      # a few broken weak chips do no harm; a missing hand chip would
                return cid, f"error {type(e).__name__}", None, None
            raise
        x = x[:2].astype(np.float32)
        bad = ~np.isfinite(x).all(0) | (x == 0).all(0)
        x = np.clip(x, *CLIP)
        x[:, bad] = np.nan
        y = np.where((y[0] == 0) | (y[0] == 1), y[0], -1).astype(np.int8)
        y[bad] = -1
        if weak and (y >= 0).mean() < 0.3:
            return cid, "mostly cloud or no data", None, None
        return cid, b, x.astype(np.float16), y

    fx, fy = out / f"{group}_x.npy", out / f"{group}_y.npy"
    X = np.lib.format.open_memmap(fx, "w+", np.float16, (len(ids), 2, SIZE, SIZE))
    Y = np.lib.format.open_memmap(fy, "w+", np.int8, (len(ids), SIZE, SIZE))
    kept, bounds, dropped, t = [], [], {}, time.time()
    with ThreadPoolExecutor(12) as ex:
        for start in range(0, len(ids), 48):               # small blocks keep the memory use low
            for cid, b, x, y in ex.map(one, ids[start:start + 48]):
                if x is None:
                    dropped[cid] = b
                    continue
                X[len(kept)], Y[len(kept)] = x, y
                kept.append(cid)
                bounds.append(b)
            print(f"  {group}: {min(start + 48, len(ids))}/{len(ids)} ({time.time() - t:.0f} s)", flush=True)
    X.flush(); Y.flush()
    if sum(v.startswith("error") for v in dropped.values()) > 0.05 * len(ids):
        raise RuntimeError("More than 5% of the downloads failed. Check the internet setting and run prep again.")
    meta.write_text(json.dumps({"ids": kept, "bounds": bounds, "dropped": dropped}))
    why = {}
    for v in dropped.values():
        why[v] = why.get(v, 0) + 1
    print(f"{group}: {len(kept)} chips, dropped {why or 0}")
    return bounds


def prep(out: Path, o: dict) -> None:
    out.mkdir(parents=True, exist_ok=True)
    w = out / "s1_encoder.pth"
    if not w.exists():
        raw = get(WEIGHTS)
        if hashlib.sha256(raw).hexdigest() != WEIGHTS_SHA:
            raise RuntimeError("The encoder file is not the expected one")
        w.write_bytes(raw)
    g = make_groups({s: hand_split(s) for s in ("train", "valid", "test", "bolivia")})
    if o["limit"]:
        g = {k: random.Random(1).sample(v, o["limit"]) for k, v in g.items()}
    held = []
    for name in ("train", "valid", "test"):
        b = pack(out, name, g[name], weak=False)
        held += b if name != "train" else []
    pack(out, "weak", weak_ids(o["weak_per_country"]), weak=True, keep_out=held)


class Group:
    def __init__(self, data: Path, name: str):
        meta = json.loads((data / f"{name}.json").read_text())
        self.ids = meta["ids"]
        self.x = np.load(data / f"{name}_x.npy", mmap_mode="r")
        self.y = np.load(data / f"{name}_y.npy", mmap_mode="r")
        self.wet = [i for i in range(len(self.ids)) if (self.y[i] == 1).sum() >= 50]

    def crops(self, n: int, radar: bool, rng: np.random.Generator):
        """n random crops as [n, 2, CROP, CROP] dB and [n, CROP, CROP] labels. radar=True: random scale, half on water."""
        xs, ys = [], []
        for k in range(n):
            s = int(rng.integers(176, 385)) if radar else CROP
            if radar and self.wet and k % 2 == 0:
                i = self.wet[rng.integers(len(self.wet))]
                r, c = np.nonzero(self.y[i] == 1)
                j = rng.integers(len(r))
                top = int(np.clip(r[j] - rng.integers(s), 0, SIZE - s))
                left = int(np.clip(c[j] - rng.integers(s), 0, SIZE - s))
            else:
                i, top, left = rng.integers(len(self.ids)), rng.integers(SIZE - s + 1), rng.integers(SIZE - s + 1)
            x = torch.from_numpy(self.x[i][:, top:top + s, left:left + s].astype(np.float32))[None]
            y = torch.from_numpy(self.y[i][top:top + s, left:left + s].astype(np.float32))[None, None]
            if s != CROP:
                x = F.interpolate(x, size=(CROP, CROP), mode="nearest")      # keeps NaN pixels separate and speckle sharp
                y = F.interpolate(y, size=(CROP, CROP), mode="nearest")
            q, f = int(rng.integers(4)), bool(rng.integers(2))
            x, y = torch.rot90(x, q, (2, 3)), torch.rot90(y, q, (2, 3))
            xs.append(x.flip(3) if f else x)
            ys.append(y.flip(3) if f else y)
        return torch.cat(xs), torch.cat(ys)[:, 0].long()


def radar_noise(x: torch.Tensor) -> torch.Tensor:
    """dB in, dB out: a small level shift per channel, and mild extra speckle on 30% of the crops."""
    n = x.shape[0]
    x = x + torch.randn(n, 2, 1, 1, device=x.device).clamp(-2, 2) * 0.7
    on = torch.rand(n, 1, 1, 1, device=x.device) < 0.3
    looks = torch.empty(n, 1, 1, 1, device=x.device).uniform_(8, 30)
    gain = torch.distributions.Gamma(looks.expand_as(x), looks.expand_as(x)).sample().clamp_min(1e-3)
    return torch.where(on, x + 10 * torch.log10(gain), x)


def normalise(x: torch.Tensor) -> torch.Tensor:
    m, s = (torch.tensor(v, device=x.device).view(1, 2, 1, 1) for v in (MEAN, STD))
    return torch.nan_to_num((x - m) / s, nan=0.0)


# --------------------------------------------------------------------------- model and loss

def build(arch: str, encoder: Path | None) -> torch.nn.Module:
    import segmentation_models_pytorch as smp
    if arch == "segformer":                               # no Sentinel-1 weights exist for this encoder: ImageNet instead
        return smp.Segformer(encoder_name="mit_b2", encoder_weights="imagenet" if encoder else None, in_channels=2, classes=1)
    cls = {"unet": smp.Unet, "unetplusplus": smp.UnetPlusPlus, "deeplabv3plus": smp.DeepLabV3Plus}[arch]
    net = cls(encoder_name="resnet50", encoder_weights=None, in_channels=2, classes=1)
    if encoder:
        sd = {k: v for k, v in torch.load(encoder, map_location="cpu", weights_only=True).items() if not k.startswith("fc.")}
        own = net.encoder.state_dict()
        missing = [k for k in own if k not in sd and not k.endswith("num_batches_tracked")]
        assert not missing, f"encoder weights do not fit: {missing[:3]}"
        net.encoder.load_state_dict({**own, **{k: v for k, v in sd.items() if k in own}})
    return net


def lovasz(p: torch.Tensor, t: torch.Tensor) -> torch.Tensor:
    """Lovász hinge over all valid pixels (Berman et al., 2018): a direct stand-in for IoU."""
    if t.sum() == 0:
        return p.sum() * 0
    err, order = torch.sort(1 - p * (2 * t - 1), descending=True)
    g = t[order]
    inter, union = g.sum() - g.cumsum(0), g.sum() + (1 - g).cumsum(0)
    jac = 1 - inter / union
    jac = torch.cat([jac[:1], jac[1:] - jac[:-1]])
    return (F.relu(err) * jac).sum()


def loss_fn(kind: str, logit: torch.Tensor, y: torch.Tensor) -> torch.Tensor:
    logit = logit.float()[:, 0]
    ok = y >= 0
    if not ok.any():
        return logit.sum() * 0
    p, t = logit[ok], y[ok].float()
    bce = F.binary_cross_entropy_with_logits(p, t)
    q = p.sigmoid()
    tp, fp, fn = (q * t).sum(), (q * (1 - t)).sum(), ((1 - q) * t).sum()
    if kind == "bce_dice":
        extra = 1 - (2 * tp + 1) / (2 * tp + fp + fn + 1)
    elif kind == "focal_tversky":                       # a missed water pixel costs more than a false one
        extra = (1 - (tp + 1) / (tp + 0.3 * fp + 0.7 * fn + 1)).clamp_min(1e-6) ** 0.75
    elif kind == "lovasz":
        extra = lovasz(p, t)
    else:
        raise ValueError(kind)
    return 0.5 * bce + 0.5 * extra


# --------------------------------------------------------------------------- training

def amp():
    return torch.autocast(DEV.type, dtype=torch.float16, enabled=DEV.type == "cuda")


@torch.no_grad()
def probs(net, x: torch.Tensor, tta: bool = False) -> torch.Tensor:
    x, total = normalise(x), 0
    views = [(q, f) for q in range(4) for f in (False, True)] if tta else [(0, False)]
    for q, f in views:
        v = torch.rot90(x.flip(3) if f else x, q, (2, 3))
        with amp():
            p = net(v)
        p = torch.rot90(p.float().sigmoid(), -q, (2, 3))
        total = total + (p.flip(3) if f else p)
    return (total / len(views))[:, 0]


def score(tp, fp, fn) -> dict:
    d = lambda a, b: float(a / b) if b else 0.0
    return {"iou": d(tp, tp + fp + fn), "f1": d(2 * tp, 2 * tp + fp + fn), "precision": d(tp, tp + fp), "recall": d(tp, tp + fn)}


@torch.no_grad()
def validate(net, g: Group, batch: int = 8) -> dict:
    net.eval()
    c = np.zeros(3)
    for i in range(0, len(g.ids), batch):
        p = probs(net, torch.from_numpy(g.x[i:i + batch].astype(np.float32)).to(DEV)) > 0.5
        y = torch.from_numpy(np.array(g.y[i:i + batch])).to(DEV)
        c += [int((p & (y == 1)).sum()), int((p & (y == 0)).sum()), int((~p & (y == 1)).sum())]
    return score(*c)


def fit(cfg: dict, seed: int, train: Group, valid: Group, o: dict, encoder: Path, init: Path | None, save: Path, weak: bool) -> dict:
    random.seed(seed); np.random.seed(seed); torch.manual_seed(seed)
    rng = np.random.default_rng(seed)
    net = build(cfg["arch"], None if init else encoder)
    if init:
        net.load_state_dict(torch.load(init, map_location="cpu", weights_only=True))
    net.to(DEV)
    ema = copy.deepcopy(net).eval().requires_grad_(False)
    enc = {id(p) for p in net.encoder.parameters()}
    rest = [p for p in net.parameters() if id(p) not in enc]
    k = 0.5 if init else 1.0                              # gentler steps when refining a pre-trained model
    opt = torch.optim.AdamW([{"params": list(net.encoder.parameters()), "lr": 1e-4 * k}, {"params": rest, "lr": 5e-4 * k}],
                            weight_decay=1e-2)
    epochs, iters = (o["weak_epochs"], o["weak_iters"]) if weak else (o["epochs"], o["iters"])
    total, warm = epochs * iters, max(1, int(0.05 * epochs * iters))
    sched = torch.optim.lr_scheduler.LambdaLR(
        opt, lambda s: (s + 1) / warm if s < warm else 0.01 + 0.99 * 0.5 * (1 + np.cos(np.pi * (s - warm) / max(1, total - warm))))
    scaler = torch.amp.GradScaler(DEV.type, enabled=DEV.type == "cuda")
    radar, best, hist, step, t0 = cfg["aug"] == "radar", {"iou": -1.0}, [], 0, time.time()
    for ep in range(1, epochs + 1):
        net.train()
        run = 0.0
        for _ in range(iters):
            x, y = train.crops(o["batch"], radar, rng)
            x, y = x.to(DEV), y.to(DEV)
            x = normalise(radar_noise(x) if radar else x)
            with amp():
                out = net(x)
            loss = loss_fn(cfg["loss"], out, y)
            opt.zero_grad(set_to_none=True)
            scaler.scale(loss).backward()
            scaler.unscale_(opt)
            torch.nn.utils.clip_grad_norm_(net.parameters(), 1.0)
            scaler.step(opt)
            scaler.update()
            sched.step()
            step += 1
            run += float(loss)
            d = min(0.995, (1 + step) / (10 + step))
            with torch.no_grad():
                for a, b in zip(ema.state_dict().values(), net.state_dict().values()):
                    a.lerp_(b, 1 - d) if a.is_floating_point() else a.copy_(b)
        v = validate(ema, valid)
        hist.append({"epoch": ep, "loss": run / iters, **v})
        if v["iou"] > best["iou"]:
            best = {**v, "epoch": ep}
            torch.save(ema.state_dict(), save)
        if ep % 5 == 0 or ep == epochs:
            print(f"    epoch {ep:3d}  loss {run / iters:.3f}  valid IoU {v['iou']:.4f}  best {best['iou']:.4f} (ep {best['epoch']})", flush=True)
    return {"cfg": cfg, "seed": seed, "best": best, "minutes": round((time.time() - t0) / 60, 1), "history": hist}


def tag(cfg: dict) -> str:
    return f"{cfg['arch']}-{cfg['aug']}-{cfg['loss']}-{'weak' if cfg['weak'] else 'hand'}"


class OutOfTime(Exception):
    pass


def run_cfg(cfg: dict, o: dict, data: Path, out: Path, groups: dict, deadline: float) -> dict:
    """Mean validation IoU over the seeds; finished seeds are read from disk."""
    init = None
    enc = data / "s1_encoder.pth"

    def once(path: Path, f):
        if not path.with_suffix(".json").exists():
            if time.time() > deadline:
                raise OutOfTime
            r = f()
            path.with_suffix(".json").write_text(json.dumps(r, indent=1))
        return json.loads(path.with_suffix(".json").read_text())

    if cfg["weak"]:
        init = out / f"pretrain-{tag(cfg)}.pth"
        print(f"  weak-label pre-training: {tag(cfg)}")
        once(init, lambda: fit(cfg, 0, groups["weak"], groups["valid"], o, enc, None, init, weak=True))
    ious = []
    for s in o["seeds"]:
        p = out / f"{tag(cfg)}-s{s}.pth"
        print(f"  {tag(cfg)}  seed {s}", flush=True)
        ious.append(once(p, lambda: fit(cfg, s, groups["train"], groups["valid"], o, enc, init, p, weak=False))["best"]["iou"])
    return {"cfg": cfg, "tag": tag(cfg), "valid_iou": float(np.mean(ious)), "std": float(np.std(ious)), "seeds": ious}


def search(data: Path, out: Path, o: dict, hours: float) -> None:
    out.mkdir(parents=True, exist_ok=True)
    t0, deadline = time.time(), time.time() + hours * 3600
    groups = {k: Group(data, k) for k in ("train", "valid", "weak")}
    print({k: len(g.ids) for k, g in groups.items()}, "on", torch.cuda.get_device_name(0) if DEV.type == "cuda" else "CPU")
    log, done = [], True
    try:
        best = run_cfg(START, o, data, out, groups, deadline)
        log.append({"step": "start", "try": "start", **best, "kept": True})
        for name, options in STEPS:
            tried = []
            for label, change in options.items():
                print(f"\n== step {name}: {label}  (best so far {best['valid_iou']:.4f})")
                r = run_cfg({**best["cfg"], **change}, o, data, out, groups, deadline)
                tried.append({"step": name, "try": label, **r, "kept": False})
            top = max(tried, key=lambda r: r["valid_iou"])
            if top["valid_iou"] >= best["valid_iou"] + MIN_GAIN:
                top["kept"] = True
                best = {k: top[k] for k in ("cfg", "tag", "valid_iou", "std", "seeds")}
            log += tried
    except OutOfTime:
        done = False
        print("\nTime budget used up. Run `search` again: finished runs are kept.")
    if log:
        (out / "search.json").write_text(json.dumps({"finished": done, "best": best, "log": log}, indent=1))
        print(f"\n{'step':8}{'tried':18}{'valid IoU':>10}{'+/-':>8}  kept")
        for r in log:
            print(f"{r['step']:8}{r['try']:18}{r['valid_iou']:10.4f}{r['std']:8.4f}  {'yes' if r['kept'] else '-'}")
        print(f"Best: {best['tag']}   ({(time.time() - t0) / 60:.0f} min)")


# --------------------------------------------------------------------------- final test, opened once

def predict(nets, g: Group) -> np.ndarray:
    out = np.zeros((len(g.ids), SIZE, SIZE), np.float32)
    for i in range(0, len(g.ids), 4):
        x = torch.from_numpy(g.x[i:i + 4].astype(np.float32)).to(DEV)
        out[i:i + 4] = (sum(probs(n, x, tta=True) for n in nets) / len(nets)).cpu().numpy()
    return out


def counts(p: np.ndarray, y: np.ndarray, t: float) -> np.ndarray:
    w = p > t
    return np.stack([(w & (y == 1)).sum((1, 2)), (w & (y == 0)).sum((1, 2)), (~w & (y == 1)).sum((1, 2))], 1)


GROUPS = {"test128": lambda i: True,
          "official_test": lambda i: i not in UNSEEN30 and not i.startswith("Bolivia"),
          "project_test30": lambda i: i in TEST30,
          "unseen45": lambda i: i in UNSEEN30 or i.startswith("Bolivia"),
          "bolivia15": lambda i: i.startswith("Bolivia")}


def assess(cfg: dict, o: dict, out: Path, v: Group, t: Group) -> dict:
    """One experiment: seeds averaged, 8 flips, threshold from validation, then the metrics on validation and test."""
    nets = []
    for sd in o["seeds"]:
        n = build(cfg["arch"], None)
        n.load_state_dict(torch.load(out / f"{tag(cfg)}-s{sd}.pth", map_location="cpu", weights_only=True))
        nets.append(n.to(DEV).eval())
    pv, yv = predict(nets, v), np.array(v.y)
    grid = [round(x, 2) for x in np.arange(0.2, 0.71, 0.02)]
    thr = max(grid, key=lambda q: score(*counts(pv, yv, q).sum(0))["iou"])
    c = counts(predict(nets, t), np.array(t.y), thr)
    rep = {"model": tag(cfg), "ensemble": len(nets), "tta": 8, "threshold": thr,
           "valid": {**score(*counts(pv, yv, thr).sum(0)), "chips": len(v.ids)}}
    for name, f in GROUPS.items():
        m = np.array([f(i) for i in t.ids], bool)
        if m.any():
            sub = c[m]
            rng = np.random.default_rng(0)
            b = [score(*sub[rng.integers(len(sub), size=len(sub))].sum(0))["iou"] for _ in range(2000)]
            rep[name] = {**score(*sub.sum(0)), "chips": int(m.sum()), "iou_95": [float(q) for q in np.percentile(b, [2.5, 97.5])]}
    rep["per_chip"] = {i: [int(q) for q in r] for i, r in zip(t.ids, c)}
    return rep


def table(log: list, reps: dict, winner: str) -> list:
    """One row per experiment, for the slides. The winner was fixed on validation before any test score existed."""
    rows = []
    for r in log:
        e, c = reps[r["tag"]], r["cfg"]
        row = {"step": r["step"], "experiment": r["try"], "arch": c["arch"], "augmentation": c["aug"], "loss": c["loss"],
               "weak_pretraining": "yes" if c["weak"] else "no", "kept": "yes" if r["kept"] else "no",
               "final_model": "yes" if r["tag"] == winner else "no",
               "search_valid_iou_mean": round(r["valid_iou"], 4), "search_valid_iou_std": round(r["std"], 4)}
        for g in ("valid", "test128", "project_test30", "unseen45"):
            row.update({f"{g}_{k}": round(e[g][k], 4) if g in e else "" for k in ("iou", "f1", "precision", "recall")})
        rows.append(row)
    return rows


def final(data: Path, out: Path, o: dict) -> None:
    res, tab = out / "final_test.json", out / "hasil_percobaan.csv"
    if res.exists():
        print("The test was already opened; showing the saved result.\n" + res.read_text())
        return
    s = json.loads((out / "search.json").read_text())
    if not s["finished"]:
        raise SystemExit("The search is not finished. Run `search` again first; the test stays closed.")
    winner = tag(s["best"]["cfg"])                        # fixed here, from validation only
    v, t = Group(data, "valid"), Group(data, "test")
    reps = {}
    for r in s["log"]:
        if r["tag"] not in reps:
            print("  scoring", r["tag"], flush=True)
            reps[r["tag"]] = assess(r["cfg"], o, out, v, t)
    rows = table(s["log"], reps, winner)
    with open(tab, "w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0]))
        w.writeheader()
        w.writerows(rows)
    res.write_text(json.dumps({**reps[winner], "experiments": reps}, indent=1))
    print(f"\n{'experiment':16}{'IoU':>8}{'F1':>8}{'prec.':>8}{'recall':>8}   (test, {len(t.ids)} chips)")
    for r in rows:
        print(f"{r['experiment']:16}" + "".join(f"{r['test128_' + k]:8.3f}" for k in ("iou", "f1", "precision", "recall"))
              + ("   <- final model (chosen on validation)" if r["final_model"] == "yes" else ""))
    print(json.dumps({k: q for k, q in reps[winner].items() if k != "per_chip"}, indent=1))
    import zipfile
    keep = [res, tab, out / "search.json"] + sorted(out.glob("*-s[0-9].json")) + [out / f"{winner}-s{sd}.pth" for sd in o["seeds"]]
    with zipfile.ZipFile(out / "hasil_radar_optimal.zip", "w") as z:
        for f in keep:
            z.write(f, f.name)
    print("Saved", out / "hasil_radar_optimal.zip")


def main() -> None:
    a = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    a.add_argument("what", choices=["prep", "search", "final", "smoke"])
    a.add_argument("--data", type=Path, default=Path("data/radar_optimal"))
    a.add_argument("--out", type=Path, default=Path("outputs/radar_optimal"))
    a.add_argument("--hours", type=float, default=10.0, help="start no new run after this many hours")
    a.add_argument("--batch", type=int, default=None, help="default 16 (peak 4.6 GB); use 8 if the GPU runs out of memory")
    r = a.parse_args()
    o = dict(SMOKE if r.what == "smoke" else FULL)
    if r.batch:
        o["batch"] = r.batch
    if r.what == "smoke":
        r.data, r.out = r.data.with_name(r.data.name + "_smoke"), r.out.with_name(r.out.name + "_smoke")
    if r.what in ("prep", "smoke"):
        prep(r.data, o)
    if r.what in ("search", "smoke"):
        search(r.data, r.out, o, r.hours)
    if r.what in ("final", "smoke"):
        final(r.data, r.out, o)


if __name__ == "__main__":
    main()
