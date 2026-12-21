"""Raster -> PNG helpers shared by the site's asset builder and its live server.

Every function returns uint8 RGB(A) arrays or PNG bytes; colours match the report
figures (src.viz.plots / src.viz.maps) so the site and the PDF figures read the same.
"""

from __future__ import annotations

import base64
import io

import numpy as np
from PIL import Image

from src.predict import MASK_NODATA
from src.viz.maps import CHANGE_COLORS, WATER_COLOR
from src.viz.plots import ERROR_COLORS, sar_to_display

PERMANENT_COLOR = CHANGE_COLORS[1]   # navy: JRC permanent water
DRY_COLOR = CHANGE_COLORS[0]
NODATA_COLOR = ERROR_COLORS["nodata"]
# sequential blue ramp (light -> dark) for water probability
PROB_RAMP = ["#f7f6f2", "#cce3fd", "#9dc8f7", "#6aabf1", "#338ced", "#2370cd", "#1757ac", "#0e3d7e"]


# second sequential ramp (orange, light -> dark) for flood susceptibility, so it never reads as water
RISK_RAMP = ["#fbf3ec", "#fbd9c4", "#f8b994", "#f49565", "#ec6c35", "#cf511c", "#a33e14", "#74290c"]


def hex_rgb(h: str) -> np.ndarray:
    return np.array([int(h[i:i + 2], 16) for i in (1, 3, 5)], dtype=np.uint8)


def png_bytes(rgb: np.ndarray) -> bytes:
    """[H, W, 3|4] uint8 (or float in [0, 1]) -> PNG bytes."""
    a = np.asarray(rgb)
    if a.dtype != np.uint8:
        a = (np.clip(a, 0, 1) * 255).round().astype(np.uint8)
    buf = io.BytesIO()
    Image.fromarray(a).save(buf, format="PNG", optimize=True)
    return buf.getvalue()


def jpeg_bytes(rgb: np.ndarray, quality: int = 85) -> bytes:
    """Photographic layers (radar, true colour) compress far better as JPEG."""
    a = np.asarray(rgb)
    if a.dtype != np.uint8:
        a = (np.clip(a, 0, 1) * 255).round().astype(np.uint8)
    buf = io.BytesIO()
    Image.fromarray(a[..., :3]).save(buf, format="JPEG", quality=quality)
    return buf.getvalue()


def data_url(rgb: np.ndarray) -> str:
    return "data:image/png;base64," + base64.b64encode(png_bytes(rgb)).decode("ascii")


def thin(a: np.ndarray, max_px: int | None) -> np.ndarray:
    """Stride a [H, W, ...] array so its longer side is at most max_px (display only)."""
    if not max_px:
        return a
    k = max(1, int(np.ceil(max(a.shape[:2]) / max_px)))
    return a[::k, ::k]


def sar_grey(db: np.ndarray, clip=(-25.0, 0.0)) -> np.ndarray:
    """SAR band in dB (NaN = NoData) -> [H, W, 3] uint8 grey; NoData drawn in the NoData grey."""
    g = (sar_to_display(db, clip) * 255).round().astype(np.uint8)
    rgb = np.repeat(g[..., None], 3, axis=-1)
    rgb[~np.isfinite(db)] = hex_rgb(NODATA_COLOR)
    return rgb


def water_overlay(base_rgb: np.ndarray, mask: np.ndarray, alpha: float = 0.7) -> np.ndarray:
    """Tint water (mask == 1) blue on top of a uint8 RGB backdrop; NoData (255) grey."""
    out = base_rgb.astype(np.float32)
    w = mask == 1
    out[w] = (1 - alpha) * out[w] + alpha * hex_rgb(WATER_COLOR)
    out[mask == MASK_NODATA] = hex_rgb(NODATA_COLOR)
    return out.round().astype(np.uint8)


def water_map(mask: np.ndarray, permanent: np.ndarray | None = None) -> np.ndarray:
    """Flat map: dry beige, water blue, JRC permanent water navy, NoData grey."""
    rgb = np.empty(mask.shape + (3,), np.uint8)
    rgb[:] = hex_rgb(DRY_COLOR)
    rgb[mask == 1] = hex_rgb(WATER_COLOR)
    if permanent is not None:
        rgb[(mask == 1) & (permanent == 1)] = hex_rgb(PERMANENT_COLOR)
    rgb[mask == MASK_NODATA] = hex_rgb(NODATA_COLOR)
    return rgb


def change_map(change: np.ndarray) -> np.ndarray:
    rgb = np.zeros(change.shape + (3,), np.uint8)
    for cls, color in CHANGE_COLORS.items():
        rgb[change == cls] = hex_rgb(color)
    return rgb


def label_map(label: np.ndarray) -> np.ndarray:
    """Sen1Floods11 label (-1 NoData, 0 dry, 1 water) -> RGB."""
    return water_map(np.where(label < 0, MASK_NODATA, label).astype(np.uint8))


def error_map(pred: np.ndarray, label: np.ndarray) -> np.ndarray:
    """TP blue, FP orange, FN green, TN beige, no label grey (same colours as the report)."""
    rgb = np.empty(pred.shape + (3,), np.uint8)
    rgb[:] = hex_rgb(ERROR_COLORS["tn"])
    p, t = pred == 1, label == 1
    rgb[p & t] = hex_rgb(ERROR_COLORS["tp"])
    rgb[p & (label == 0)] = hex_rgb(ERROR_COLORS["fp"])
    rgb[~p & t] = hex_rgb(ERROR_COLORS["fn"])
    rgb[label < 0] = hex_rgb(ERROR_COLORS["nodata"])
    return rgb


def prob_map(prob: np.ndarray, invalid: np.ndarray | None = None, ramp_hex: list[str] = PROB_RAMP) -> np.ndarray:
    """Probability [0, 1] -> sequential ramp (default blue: light = dry, dark = water)."""
    ramp = np.stack([hex_rgb(c) for c in ramp_hex]).astype(np.float32)
    x = np.clip(np.nan_to_num(prob, nan=0.0), 0, 1) * (len(ramp) - 1)
    i = np.floor(x).astype(int).clip(0, len(ramp) - 2)
    f = (x - i)[..., None]
    rgb = ((1 - f) * ramp[i] + f * ramp[i + 1]).round().astype(np.uint8)
    invalid = ~np.isfinite(prob) if invalid is None else invalid | ~np.isfinite(prob)
    if invalid.any():
        rgb[invalid] = hex_rgb(NODATA_COLOR)
    return rgb


# ---------------------------------------------------------------- "test a new area" (src/region.py)

OUTLINE_COLOR = "#ffffff"     # edge of the top-20% risk zone (white: the zone edge sits on dark orange)
HAND_REMOVED_COLOR = "#a35fc4"  # new water dropped by the HAND filter


def zone_outline(zone: np.ndarray, width: int = 1) -> np.ndarray:
    """Boolean edge pixels of a zone mask (inner boundary, `width` px thick)."""
    from scipy import ndimage

    zone = np.asarray(zone, bool)
    return zone & ~ndimage.binary_erosion(zone, iterations=width, border_value=0)


def risk_map(rank: np.ndarray, zone: np.ndarray | None = None) -> np.ndarray:
    """Within-region risk rank [0, 1] on the susceptibility ramp, with the high-risk zone outlined."""
    rgb = prob_map(rank, ramp_hex=RISK_RAMP)
    if zone is not None:
        rgb[zone_outline(zone)] = hex_rgb(OUTLINE_COLOR)
    return rgb


def flood_map(flood: np.ndarray, already: np.ndarray | None = None, removed: np.ndarray | None = None) -> np.ndarray:
    """New flood water orange, water that was already there (permanent / before) navy, water dropped by
    the HAND filter purple, dry beige, NoData grey."""
    rgb = np.empty(flood.shape + (3,), np.uint8)
    rgb[:] = hex_rgb(DRY_COLOR)
    if already is not None:
        rgb[already] = hex_rgb(PERMANENT_COLOR)
    if removed is not None:
        rgb[removed] = hex_rgb(HAND_REMOVED_COLOR)
    rgb[flood == 1] = hex_rgb(CHANGE_COLORS[2])
    rgb[flood == MASK_NODATA] = hex_rgb(NODATA_COLOR)
    return rgb


# --------------------------------------------------------------------------- whole-area tabs (Real floods / radar pair)
# Before / During / New flood water maps of the "Real floods" card (scripts/make_whole_area_views.py) and the
# "Before + during the flood" upload mode: one water blue, new flood water brick, receded as an RGBA overlay.

WA_BLUE = np.array([0x2F, 0x65, 0xA3], np.float32)
WA_BRICK = np.array([0xC8, 0x55, 0x3D], np.float32)
WA_RECEDED = np.array([0xED, 0xA1, 0x00], np.float32)     # the case studies' receded colour (--receded)
WA_DRY = np.array([0xF2, 0xEF, 0xE6], np.float32)         # the case studies' dry colour (--dry)
WA_NODATA = np.array([0x9E, 0x9E, 0x9E], np.float32)
WA_DIM = 0.25
BLUE_DIM = (WA_DIM * WA_BLUE + (1 - WA_DIM) * WA_DRY).round()       # #2F65A3 at 25% opacity over the dry colour


def flat_water(mask: np.ndarray) -> np.ndarray:
    """All water one blue, dry cream, NoData grey."""
    rgb = np.empty(mask.shape + (3,), np.float32)
    rgb[:] = WA_DRY
    rgb[mask == 1] = WA_BLUE
    rgb[mask == MASK_NODATA] = WA_NODATA
    return rgb.astype(np.uint8)


def new_flood_map(change: np.ndarray) -> np.ndarray:
    """Already water / sea in dim blue, new flood water in brick; receded drawn as dry (it has its own overlay)."""
    rgb = np.empty(change.shape + (3,), np.float32)
    rgb[:] = WA_DRY
    rgb[change == 1] = BLUE_DIM
    rgb[change == 2] = WA_BRICK
    rgb[change == MASK_NODATA] = WA_NODATA
    return rgb.astype(np.uint8)


def receded_overlay(change: np.ndarray) -> np.ndarray:
    rgba = np.zeros(change.shape + (4,), np.uint8)
    rgba[change == 3, :3] = WA_RECEDED.astype(np.uint8)
    rgba[change == 3, 3] = 255
    return rgba
