"""The Phase 16 radar models (outputs/radar_optimal/) in the form the rest of the code uses.

`load_radar(exp)` returns the same (models, cfg, device) as src.predict.load_runs, so region maps, chips and
uploads run them without a second code path. What differs from the older runs is carried along:
- cfg["threshold"]: the water threshold chosen on validation with the ensemble (not 0.5);
- each model averages 8 views (4 rotations x mirror) inside forward, as in training/radar_optimal/radar_opt.py.
"""

from __future__ import annotations

from pathlib import Path

import torch

REPO = Path(__file__).resolve().parents[1]
FOLDER = REPO / "outputs" / "radar_optimal"
STATS = REPO / "configs" / "radar_s1_stats.json"       # VV, VH mean and std the Sentinel-1 encoder was trained with
CLIP = (-50.0, 10.0)
SEEDS = (0, 1, 2)
MODELS = {
    "unet_radar": {"tag": "unet-radar-bce_dice-weak", "arch": "unet", "threshold": 0.42},
    "segformer_radar": {"tag": "segformer-radar-bce_dice-weak", "arch": "segformer", "threshold": 0.56},
}
MAIN = "unet_radar"        # the site's model; its maps are the only source of km2


class EightViews(torch.nn.Module):
    """Logit of the mean water probability over 4 rotations x mirror."""

    def __init__(self, net: torch.nn.Module):
        super().__init__()
        self.net = net

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        total = 0
        for flip in (False, True):
            for q in range(4):
                p = self.net(torch.rot90(x.flip(3) if flip else x, q, (2, 3))).float().sigmoid()
                p = torch.rot90(p, -q, (2, 3))
                total = total + (p.flip(3) if flip else p)
        return torch.logit(total / 8, eps=1e-6)


def build(arch: str) -> torch.nn.Module:
    import segmentation_models_pytorch as smp
    if arch == "segformer":
        return smp.Segformer(encoder_name="mit_b2", encoder_weights=None, in_channels=2, classes=1)
    return smp.Unet(encoder_name="resnet50", encoder_weights=None, in_channels=2, classes=1)


def files(exp: str) -> list[Path]:
    return [FOLDER / f"{MODELS[exp]['tag']}-s{s}.pth" for s in SEEDS]


def config(exp: str) -> dict:
    return {"name": exp, "threshold": MODELS[exp]["threshold"], "train": {"amp": "auto"},
            "data": {"inputs": "s1", "stats": str(STATS), "sar_clip": list(CLIP)}}


def load_radar(exp: str = MAIN, device=None):
    from src.utils.device import get_device

    missing = [p.name for p in files(exp) if not p.exists()]
    if missing:
        raise FileNotFoundError(f"model files missing in {FOLDER}: {', '.join(missing)}")
    device = torch.device(device) if device is not None else get_device("auto")
    nets = []
    for p in files(exp):
        net = build(MODELS[exp]["arch"])
        net.load_state_dict(torch.load(p, map_location="cpu", weights_only=True))
        nets.append(EightViews(net).to(device).eval())
    return nets, config(exp), device
