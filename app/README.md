# Presentation website

A local website for presenting the project. It runs on the laptop with no internet.

| Section | What it shows |
|---|---|
| **Try the model** | Pick any of the 30 Sen1Floods11 test chips (or the 45 never-seen ones) and one of the two radar models, the new U-Net (default) or the new SegFormer. The 3-seed ensemble runs live on the GPU, and the site shows the water probability, the prediction over radar, and an error map scored against the hand label. "Compare all" runs both on the same chip. |
| **Your own image** | Drop a radar GeoTIFF with 2 bands (Sentinel-1 VV and VH in dB). Optical images are not accepted. The site returns the water area in km² and a mask GeoTIFF to download. There's a ready-made Demak sample (radar, 9 Feb 2024). |
| **Results** | IoU, F1, precision and recall of five methods (Otsu, the first U-Net as baseline, DeepLabV3+, SegFormer, the new U-Net) on three labelled datasets, from `configs/radar_model_scores.json`. The earlier experiments E1–E7 are in a closed section. |
| **Flood risk** | The susceptibility model trained on Demak wave 1, scored on wave 2 and on South Kalimantan: the metrics, what raises the risk, and the risk maps in the map viewer. It needs `python -m src.susceptibility` before `build_assets`. |
| **Case studies** | One tab per event (Demak 2024 and South, Central and West Kalimantan 2021; West is marked as a hard case for radar). Each has the water timeline against daily rain, plus a zoomable side-by-side map viewer with water, radar, optical and change layers for both waves. Also the radar-vs-optical agreement and the cloud cover. |
| **Test a new area** | Pick a prepared area (`data/regions/<name>/region.json`). One run maps the flood with the new U-Net (minus JRC permanent water and the pre-flood water, then a HAND > 15 m filter, km² before and after it), rates flood potential from the landscape alone (CNN, 3 seeds, main model; logistic regression as the baseline; top-20% zone outlined), scores it against the radar flood (AUC, top 20%, AP) and times every step. Results are cached in `outputs/regions_unet/<name>/` (`outputs/regions/` holds the maps of the first U-Net). Needs the saved susceptibility model (below). |
| **Flood events** ("Daftar kejadian banjir") | Water detection has two upload modes: **One scene** (as before) and **Before + during the flood** (title, two dates, two S1 scenes → the new U-Net on both → change map with JRC and the HAND filter when a prepared area covers the scenes, shown in the "Real floods" card). A result can be saved to the event list (`data/kejadian/<id>/`: meta.json, change.tif, tab pictures; never the raw radar). Six built-in events (Demak waves 1 and 2, Cirebon, South Kalimantan, Brebes, Ngawi/Madiun) are read only. Flood-prone areas picks its training and scoring floods from this list. |
| **Test your own area** ("Uji daerah sendiri", under Flood-prone areas) | Upload a 14-feature stack (and flood maps) for any area, or click a ready-made example. Two paths: **New area** uses the combined 8-area model as it is; **Has a flood history** trains a history model on the area's earlier flood, on this laptop, with the Demak wave 1 recipe, and scores the combined model beside it. Format below. |

## Run it

From the project root, with the venv active:

```powershell
pip install fastapi==0.165.2 uvicorn==0.55.0 python-multipart==0.0.34
```

```powershell
python -m app.build_assets
```

```powershell
python -m app.server
```

Then open http://127.0.0.1:8000.

- **`build_assets`** takes about 30 s and only needs re-running when results or Demak outputs change. It reads:
  - `outputs/results.csv`;
  - the runs' `per_chip_test.csv`;
  - `data/work`;
  - `outputs/<event>` and `data/indonesia/<event>` for each case study (`EVENTS` in `build_assets.py`).
- **Test a new area** needs the saved susceptibility models once (~2 min on the GPU):
  `python -m src.susceptibility --masks outputs/indonesia/demak_2024 --save-model`
  (writes `outputs/susceptibility_model/`: 3 CNN seeds + `logreg.json` + `model.json`). The same pipeline runs from
  the shell: `python -m src.region --region demak_2024`.
- **Upload sample only:** `python -m app.build_assets --sample-only` writes `app/samples/` and leaves
  `app/static/assets/` untouched.
- **`server`** loads the new U-Net at start-up. SegFormer loads the first time it's used, which takes a few seconds once.
  Both need `outputs/radar_optimal/{unet,segformer}-radar-bce_dice-weak-s{0,1,2}.pth` (`src/radar_model.py`).
- **After a change of radar model**, run `scripts/build_web_unet.py` instead of `build_assets`: it refreshes scores, chips and
  case studies but leaves the flood-potential maps alone, which were trained on flood maps of the first U-Net.
- **Options:**
  - `--device cpu` forces the CPU.
  - `--port 8080` changes the port.
  - `--warm unet_radar segformer_radar` preloads both models before the talk.
- **API:** the reference is at `/api/docs`.

## Test your own area: input format

Two GeoTIFFs, both in **EPSG:4326**, the same format as the Demak case-study files (download them from the page,
or see `data/own_area_examples/`):

1. **14-feature file**, about 30 m (0.000269°): 14 bands in this order, named like this (bands without names are read
   in this order, with a note): `elev, slope, hand, upa, occurrence, wc_10, wc_20, wc_30, wc_40, wc_50, wc_60, wc_80,
   wc_90, wc_95` (as `data/indonesia/demak_2024/demak_2024_terrain30m.tif`, written by `src.gee.terrain`). The site
   derives `log_upa` and `dist_river_km` with `src.susceptibility.derive_features` (the training code) and orders the
   features as the model's `model.json` lists them. At most 200 MB. Checked: band count, names and order, CRS,
   resolution, value ranges.
2. **Flood water map**, about 10 m: 1 band of change classes (`src.predict.CHANGE_CLASSES`): 0 dry, 1 water that
   was already there (permanent, or water before), 2 new flood water, 3 water that receded, 255 NoData (as
   `outputs/web_unet/demak_2024/demak_2024_wave1_change.tif`). It must cover the same area as the feature file
   (edges within one 30 m cell). At most 300 MB. It becomes 30 m labels with the training rule (`label_rule` in
   `model.json`): a cell is flooded when at least half of its 3 × 3 pixels are class 2; cells that are mostly
   class 1 or 3, or mostly NoData, are left out. The Demak wave 1 map of the first U-Net gives 96,075 flooded cells, as in `model.json`.

| Path | Inputs | Model |
|---|---|---|
| New area (no history) | features (+ optional test flood map) | `outputs/susceptibility_experiments/train_all_regions/` as it is |
| Has a flood history | features + earlier flood map (+ optional later flood map) | trained here: logistic regression + CNN U-Net ResNet-18, seeds 0, 1, 2, 30 epochs × 40 steps, Ensemble 50/50 rank average (`train_saved_model`); 1 CNN seed when 3 would take over 3 minutes |

With a test map the page shows AUC, AP and the share of flooded cells in the watch zone (top 20%; a random map holds
20%). The files are processed on this computer (`/api/own/run`, one job at a time on the GPU, progress polled from
`/api/own/job/<id>`); uploads and the trained history model are deleted when the job ends. The examples need
`python scripts/make_own_area_examples.py` once (runs the new U-Net on the example areas, about a minute on the GPU); their results
are cached in `outputs/own_area/examples/`.

## Files

| File | Role |
|---|---|
| `server.py` | FastAPI app: the static site plus the `/api` routes (chip images, live prediction, upload, download, regions, your own area) |
| `build_assets.py` | Writes `static/assets/` (results, chip index, Demak layers) and `samples/` (the upload sample, git-ignored) |
| `render.py` | Raster-to-PNG/JPEG colouring, with the same colours as the report figures |
| `static/` | `index.html`, `style.css` and `app.js` (vanilla JS, no CDN) |

**Flood report:** `GET /api/report/{event}` returns the report of a "Real floods" card. It uses the saved LLM text in
`docs/laporan_sap/hasil/gpt-5-mini/` (git-ignored) if it is there and passes every check in `src/flood_report.py`;
otherwise it returns the fixed-sentence report, labelled as made without AI. No LLM is called.

**Safety:** the server only listens on 127.0.0.1. Chip ids and sample names are looked up in fixed lists and never used as paths. Uploads are capped at 400 MB and 6,000 px per side.
