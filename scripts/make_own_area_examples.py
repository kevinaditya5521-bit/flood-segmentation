"""Ready-made inputs for "Uji daerah sendiri" (src/own_area.py), in the upload format: data/own_area_examples/.

    python scripts/make_own_area_examples.py
    python scripts/make_own_area_examples.py --cirebon-from-cache   # only the Cirebon event (built-in event list)

* demak_features_30m.tif     the Demak 14-band stack (data/indonesia/demak_2024/demak_2024_terrain30m.tif)
* demak_wave1_change_10m.tif  E1 change map of wave 1 (9 Feb vs 28 Jan), outputs/indonesia/demak_2024/
* demak_16mar_change_10m.tif  E1 change map of the 16 Mar rain flood, from the "Test a new area" pipeline
* brebes_*, ngawi_*           the final-test areas (Brebes Feb 2024, Ngawi/Madiun Mar 2025; ngawi2019_* Mar 2019)

The test maps come from src.region.run_region (E1 on the flood and before scenes, JRC permanent water, the
HAND filter), written as change classes so that src.own_area.change_labels gives exactly the labels the
website scored: 2 = the flood map's new water (after the HAND filter), 1 = water that was already there
(JRC permanent water, or water before that is still wet), 3 = water before that is gone, 0 = dry (also
new water the HAND filter dropped), 255 = NoData. The feature stacks are the region's stack resampled
onto the radar's 30 m grid, as the pipeline does, so the scores match the cached results.
Runs E1 on three areas (about a minute on a GPU); writes nothing outside data/own_area_examples/.
"""

from __future__ import annotations

import json
import shutil
import sys
import tempfile
from pathlib import Path

import numpy as np
import rasterio

REPO = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO))

from src import region as rg  # noqa: E402
from src.gee.terrain import TERRAIN_BANDS  # noqa: E402
from src.own_area import EXAMPLES  # noqa: E402
from src.predict import MASK_NODATA, load_runs, write_mask  # noqa: E402
from src.susceptibility import load_saved_model  # noqa: E402

AREAS = {"demak": "demak_2024_16mar", "brebes": "brebes_2024_02", "ngawi": "ngawi_madiun_2025_03",
         "ngawi2019": "ngawi_madiun_2019_03"}   # 2019: only for the test that the three final tests average 0.876


def change_from_arrays(a: dict) -> np.ndarray:
    water, flood, perm, before = a["water"], a["flood"], a["permanent"] == 1, a["before"]
    wet = water == 1
    was = before == 1 if before is not None else np.zeros_like(wet)
    c = np.zeros(flood.shape, np.uint8)
    c[was & ~wet & ~perm] = 3
    c[(was & wet) | perm] = 1
    c[flood == 1] = 2
    nodata = (water == MASK_NODATA) | (flood == MASK_NODATA)
    if before is not None:
        nodata |= before == MASK_NODATA
    c[nodata] = MASK_NODATA
    return c


def write_features(path: Path, region: dict, p_flood: dict) -> None:
    files = rg.region_files(region)
    terrain, names, p_t = rg.validate_terrain(files["terrain"])
    shape30, t30 = rg.grid30(p_flood)
    terrain = rg.resample(terrain, p_t, shape30, t30, p_flood["crs"], rasterio.enums.Resampling.bilinear)
    terrain = np.stack([terrain[names.index(n)] for n in TERRAIN_BANDS]).astype(np.float32)
    prof = {"driver": "GTiff", "dtype": "float32", "count": len(TERRAIN_BANDS), "height": shape30[0],
            "width": shape30[1], "crs": p_flood["crs"], "transform": t30, "nodata": np.nan, "compress": "deflate",
            "predictor": 3, "tiled": True}
    with rasterio.open(path, "w", **prof) as dst:
        dst.write(terrain)
        for i, n in enumerate(TERRAIN_BANDS, 1):
            dst.set_band_description(i, n)


def cirebon_from_cache() -> None:
    """Cirebon Jan 2025 (a built-in flood event): the change map from the masks the "Test a new area" pipeline
    already cached in outputs/regions/cirebon/ (E1 before + flood, HAND-filtered new water) and the JRC file, so
    nothing is run again."""
    name = "cirebon"
    region = rg.get_region(name)
    files = rg.region_files(region)
    d = rg.CACHE_ROOT / name
    read = lambda p: rasterio.open(p).read(1)  # noqa: E731
    water, flood, before = read(d / f"{name}_water_e1.tif"), read(d / f"{name}_new_flood_water.tif"), \
        read(d / f"{name}_before_water_e1.tif")
    p_flood = rg.validate_s1(files["s1_flood"])
    with rasterio.open(files["jrc"]) as src:
        j, pj = src.read(1).astype(np.float32)[None], src.profile.copy()
    perm = rg.resample(j, pj, water.shape, p_flood["transform"], p_flood["crs"], rasterio.enums.Resampling.nearest)[0]
    c = change_from_arrays({"water": water, "flood": flood, "before": before,
                            "permanent": (np.nan_to_num(perm, nan=0.0) >= 0.5).astype(np.uint8)})
    write_mask(EXAMPLES / "cirebon_flood_change_10m.tif", c, {"crs": p_flood["crs"], "transform": p_flood["transform"],
                                                              "width": c.shape[1], "height": c.shape[0]})
    print("cirebon_flood_change_10m.tif from the cached masks")


def main() -> None:
    import torch

    if "--cirebon-from-cache" in sys.argv:
        cirebon_from_cache()
        return

    EXAMPLES.mkdir(parents=True, exist_ok=True)
    dev = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    loaded = load_runs([REPO / "outputs" / f"e1_unet_s1_s{s}" for s in (42, 0, 1)], dev)
    bundle = load_saved_model(device=dev)
    manifest = {}
    for short, name in AREAS.items():
        region = rg.get_region(name)
        with tempfile.TemporaryDirectory() as tmp:
            s = rg.run_region(name, loaded, bundle, Path(tmp), log=lambda *_: None)
        a = s["arrays"]
        c = change_from_arrays(a)
        p_flood = rg.validate_s1(rg.region_files(region)["s1_flood"])
        tag = "16mar" if short == "demak" else "flood"
        prof10 = {"crs": p_flood["crs"], "transform": p_flood["transform"], "width": c.shape[1], "height": c.shape[0]}
        write_mask(EXAMPLES / f"{short}_{tag}_change_10m.tif", c, prof10)
        if short != "demak":
            write_features(EXAMPLES / f"{short}_features_30m.tif", region, p_flood)
        manifest[short] = {"region": name, "test_change": f"{short}_{tag}_change_10m.tif",
                           "flooded_cells_website": s["label_counts"]["flooded"]}
        print(name, "flooded cells", s["label_counts"]["flooded"])
    shutil.copyfile(REPO / "data" / "indonesia" / "demak_2024" / "demak_2024_terrain30m.tif", EXAMPLES / "demak_features_30m.tif")
    shutil.copyfile(REPO / "outputs" / "indonesia" / "demak_2024" / "demak_2024_wave1_change.tif",
                    EXAMPLES / "demak_wave1_change_10m.tif")
    (EXAMPLES / "manifest.json").write_text(json.dumps(manifest, indent=1), encoding="utf-8")
    for p in sorted(EXAMPLES.glob("*.tif")):
        print(f"{p.name:34s} {p.stat().st_size / 1e6:6.1f} MB")


if __name__ == "__main__":
    main()
