# Presentation website

A local website for presenting the project. It runs on the laptop with no internet.

| Section | What it shows |
|---|---|
| **Try the model** | Pick any of the 30 Sen1Floods11 test chips and any of E1–E5. The 3-seed ensemble runs live on the GPU, and the site shows the water probability, the prediction over radar, and an error map scored against the hand label. "Compare all" runs every model on the same chip. |
| **Your own image** | Drop a GeoTIFF: 2 bands for S1 (VV and VH in dB), which uses E1, or 13 bands for S2, which uses E2. The site returns the water area in km² and a mask GeoTIFF to download. There's a ready-made Demak sample (radar, 9 Feb 2024). |
| **Results** | Test IoU per experiment, with each seed shown, the thresholding baselines, and the RQ1/RQ2 conclusions. |
| **Flood risk** | The susceptibility model trained on Demak wave 1, scored on wave 2 and on South Kalimantan: the metrics, what raises the risk, and the risk maps in the map viewer. It needs `python -m src.susceptibility` before `build_assets`. |
| **Case studies** | One tab per event (Demak 2024 and South, Central and West Kalimantan 2021; West is marked as a hard case for radar). Each has the water timeline against daily rain, plus a zoomable side-by-side map viewer with water, radar, optical and change layers for both waves. Also the radar-vs-optical agreement and the cloud cover. |
| **Test a new area** | Pick a prepared area (`data/regions/<name>/region.json`). One run maps the flood with E1 (minus JRC permanent water and the pre-flood water, then a HAND > 15 m filter, km² before and after it), rates flood potential from the landscape alone (CNN, 3 seeds, main model; logistic regression as the baseline; top-20% zone outlined), scores it against the radar flood (AUC, top 20%, AP) and times every step. Results are cached in `outputs/regions/<name>/`. Needs the saved susceptibility model (below). |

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
- **`server`** loads E1 at start-up. Other models load the first time they're used, which takes a few seconds once.
- **Options:**
  - `--device cpu` forces the CPU.
  - `--port 8080` changes the port.
  - `--warm e1_unet_s1 e2_unet_s2` preloads more models before the talk.
- **API:** the reference is at `/api/docs`.

## Files

| File | Role |
|---|---|
| `server.py` | FastAPI app: the static site plus the `/api` routes (chip images, live prediction, upload, download) |
| `build_assets.py` | Writes `static/assets/` (results, chip index, Demak layers) and `samples/` (the upload sample, git-ignored) |
| `render.py` | Raster-to-PNG/JPEG colouring, with the same colours as the report figures |
| `static/` | `index.html`, `style.css` and `app.js` (vanilla JS, no CDN) |

**Safety:** the server only listens on 127.0.0.1. Chip ids and sample names are looked up in fixed lists and never used as paths. Uploads are capped at 400 MB and 6,000 px per side.
