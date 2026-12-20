"""High-resolution EDA figures for slides, with the same plotting code as notebooks/01_eda.ipynb.

    python scripts/eda_figures.py      # -> outputs/figures/eda/*.png (dpi 200) + eda_numbers.json

The cells of the notebook are copied as they are; only savefig(dpi=200) is added, and sample_chips shows
4 rows (the 4 wettest train chips) instead of 10 so it fits a slide. The pixel shares per split use
the notebook's own rule (section 4): -1 NoData, 0 dry, 1 water; water % over valid pixels.
"""

from __future__ import annotations

import json
import sys
from pathlib import Path

REPO = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO))

import matplotlib  # noqa: E402
matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402

from src.data.io import S1_BANDS, S2_BANDS, load_split, read_label, read_tif  # noqa: E402
from src.viz.plots import LABEL_CMAP, chip_grid  # noqa: E402

DATA_ROOT = REPO / "data" / "work"
STATS_PATH = REPO / "data" / "processed" / "norm_stats_work.json"
OUT = REPO / "outputs" / "figures" / "eda"
DPI = 200


def band_values(records, modality, n_bands, per_chip=5000, seed=0):
    rng = np.random.default_rng(seed)
    out = [[] for _ in range(n_bands)]
    for r in records:
        path = r.s1 if modality == "s1" else r.s2
        if path is None:
            continue
        arr, _ = read_tif(path)
        for c in range(n_bands):
            v = arr[c][np.isfinite(arr[c])]
            if modality == "s2":
                v = v[v != 0]
            out[c].append(rng.choice(v, min(per_chip, v.size), replace=False))
    return [np.concatenate(o) for o in out]


def save(fig, name):
    fig.savefig(OUT / name, dpi=DPI, bbox_inches="tight")
    plt.close(fig)
    print("saved", OUT / name)


def main() -> None:
    OUT.mkdir(parents=True, exist_ok=True)
    splits = {s: load_split(DATA_ROOT, s) for s in ("train", "valid", "test")}

    s1_vals = band_values(splits["train"], "s1", 2)
    fig, ax = plt.subplots(figsize=(7, 3))
    for name, v in zip(S1_BANDS, s1_vals):
        ax.hist(v, bins=100, range=(-40, 10), histtype="step", label=name, density=True)
    ax.set_xlabel("dB"); ax.set_title("S1 backscatter (train)"); ax.legend()
    save(fig, "s1_histogram.png")

    s2_vals = band_values(splits["train"], "s2", 13)
    fig, ax = plt.subplots(figsize=(10, 3))
    ax.boxplot(s2_vals, tick_labels=S2_BANDS, showfliers=False)
    ax.set_ylabel("reflectance x 10 000"); ax.set_title("S2 bands (train)")
    save(fig, "s2_boxplot.png")

    rows = []
    for split, recs in splits.items():
        for r in recs:
            label = read_label(r.label)
            n_valid = (label != -1).sum()
            rows.append({"split": split, "chip": r.chip_id, "country": r.country, "nodata": (label == -1).sum(),
                         "dry": (label == 0).sum(), "water": (label == 1).sum(),
                         "water_%": 100 * (label == 1).sum() / max(n_valid, 1)})
    labels = pd.DataFrame(rows)

    fig, ax = plt.subplots(figsize=(7, 3))
    ax.hist(labels["water_%"], bins=20)
    ax.set_xlabel("water % of valid pixels per chip"); ax.set_ylabel("chips")
    ax.set_title("Class imbalance per chip")
    save(fig, "class_imbalance.png")

    ordered = sorted(splits["train"], key=lambda r: -labels.set_index("chip").loc[r.chip_id, "water_%"])
    fig = chip_grid(ordered, n=4)
    save(fig, "sample_chips.png")

    from src.data.dataset import Sen1Floods11Dataset
    from src.data.transforms import build_train_transforms
    aug_ds = Sen1Floods11Dataset(DATA_ROOT, "train", inputs="s1s2", stats=STATS_PATH,
                                 transform=build_train_transforms({"seed": 7, "data": {"crop_size": 256}}))
    plain_ds = Sen1Floods11Dataset(DATA_ROOT, "train", inputs="s1s2", stats=STATS_PATH)
    idx = [r.chip_id for r in aug_ds.records].index(ordered[0].chip_id)
    fig, axes = plt.subplots(2, 5, figsize=(15, 6.4))
    draws = [plain_ds[idx]] + [aug_ds[idx] for _ in range(4)]
    for col, item in enumerate(draws):
        vh, mask = item["image"][1].numpy(), item["mask"].numpy()
        axes[0, col].imshow(vh, cmap="gray", vmin=-2.5, vmax=2.5)
        axes[0, col].contour(mask == 1, levels=[0.5], colors="#1f6fd1", linewidths=0.8)
        axes[1, col].imshow(np.clip(mask, -1, 1) + 1, cmap=LABEL_CMAP, vmin=0, vmax=2, interpolation="nearest")
        title = "original 512×512" if col == 0 else f"augmented draw {col} ({vh.shape[0]}×{vh.shape[1]})"
        axes[0, col].set_title(title, fontsize=9)
    for ax in axes.ravel():
        ax.axis("off")
    axes[0, 0].text(-0.05, 0.5, "S1 VH (normalized)\n+ water outline", transform=axes[0, 0].transAxes, ha="right", va="center", fontsize=9)
    axes[1, 0].text(-0.05, 0.5, "label", transform=axes[1, 0].transAxes, ha="right", va="center", fontsize=9)
    fig.tight_layout()
    save(fig, "augmentation.png")

    numbers = {"chips": {s: len(r) for s, r in splits.items()}, "shares": {}}
    for name, sub in list(labels.groupby("split")) + [("total", labels)]:
        t = sub[["nodata", "dry", "water"]].sum()
        numbers["shares"][name] = {"nodata_%": 100 * t.nodata / t.sum(), "dry_%": 100 * t.dry / t.sum(), "water_%": 100 * t.water / t.sum(),
                                   "water_of_valid_%": 100 * t.water / (t.water + t.dry),
                                   "all_dry_accuracy_%": 100 * t.dry / (t.water + t.dry),
                                   "chips_without_water": int((sub["water"] == 0).sum()), "n_chips": int(len(sub))}
    (OUT / "eda_numbers.json").write_text(json.dumps(numbers, indent=1), encoding="utf-8")
    for k, v in numbers["shares"].items():
        print(k, {a: round(b, 2) if isinstance(b, float) else b for a, b in v.items()})


if __name__ == "__main__":
    main()
