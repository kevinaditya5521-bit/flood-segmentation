# Findings: Phases 5–7 (working tier, hand labels; Indonesia case study)

**Setup:** Sen1Floods11 HandLabeled, working tier: 100 train / 30 valid / 30 test chips (512×512). Fixed chip lists are in `configs/tiers/work_chips.json`.
- Each experiment was trained with 3 seeds (42, 0, 1) on a Colab T4 and selected on validation IoU (best epoch, early stopping with patience 12, 40-epoch cap).
- Metric: IoU of the water class, with NoData ignored, computed from TP/FP/FN summed over all chips (never averaged per chip).
- "Flood-only" IoU also ignores pixels the JRC layer marks as permanent water.
- Choices were made on **valid**. **Test** is reported only.

Reproduce:
```
python scripts/evaluate_all.py
```
Then run `notebooks/03_results_figures.ipynb`. It writes every table and figure to `outputs/figures/`.

## Main table (mean ± std over 3 seeds)

| Experiment | Valid IoU | Test IoU | Test flood-only IoU | Test P / R |
|---|---|---|---|---|
| Otsu on VH, 9×9 median (baseline) | 0.539 | 0.486 | n/a | n/a |
| Otsu, dataset-provided masks | 0.487 | 0.495 | n/a | n/a |
| E1 U-Net · S1 | 0.592 ± 0.011 | 0.519 ± 0.008 | 0.462 ± 0.014 | 0.71 / 0.67 |
| E2 U-Net · S2 | 0.769 ± 0.012 | **0.774 ± 0.013** | 0.746 ± 0.015 | 0.87 / 0.88 |
| E3 U-Net · S1+S2 | 0.775 ± 0.002 | 0.769 ± 0.015 | 0.738 ± 0.017 | 0.90 / 0.85 |
| E4 DeepLabV3+ · S1+S2 | 0.761 ± 0.002 | 0.744 ± 0.016 | 0.711 ± 0.020 | 0.88 / 0.83 |
| E5 SegFormer-B0 · S1+S2 | **0.776 ± 0.004** | 0.769 ± 0.001 | 0.740 ± 0.001 | 0.88 / 0.86 |

### Paired bootstrap over test chips (seeds pooled, 5,000 resamples)
The difference is IoU(a) − IoU(b), with a 95% interval. An interval that contains 0 means the 30 chips can't separate the two experiments.

| a vs b | Valid diff [95% CI] | Test diff [95% CI] | Separable? |
|---|---|---|---|
| S2 vs S1 (U-Net) | +0.177 [0.097, 0.263] | +0.255 [0.116, 0.392] | **yes** |
| S1+S2 vs S1 | +0.184 [0.116, 0.257] | +0.250 [0.119, 0.389] | **yes** |
| S1+S2 vs S2 | +0.006 [−0.020, 0.032] | −0.005 [−0.029, 0.024] | no |
| SegFormer vs U-Net (S1+S2) | +0.000 [−0.017, 0.022] | −0.001 [−0.028, 0.024] | no |
| U-Net vs DeepLabV3+ | +0.015 [0.001, 0.031] | +0.025 [0.018, 0.039] | **yes** (small) |
| SegFormer vs DeepLabV3+ | +0.015 [−0.005, 0.044] | +0.024 [−0.005, 0.055] | borderline (P(a>b) ≈ 0.92) |

The flood-only versions give the same conclusions (`outputs/figures/table_bootstrap.csv`).

## RQ1: Which input works best: S1, S2 or S1+S2?
- **Optical input (S2) is far better than radar alone on this data:** about +0.18 IoU on valid and +0.25 on test. This is clearly outside the noise. S2 beats S1 on 23 of the 26 test chips that contain water.
- **S1+S2 matches S2 but doesn't beat it.** The gap is ±0.005, with intervals centred on 0. Fusion did make U-Net more stable across seeds on valid (std 0.002 vs 0.012) and shifted it toward precision: P 0.90 / R 0.85, against 0.87 / 0.88 for S2.
- **S1 alone still beats classical thresholding,** by +0.05 on valid and +0.03 on test over the best Otsu. S1 struggles most on chips with little water: on test chips with <1% water its IoU is 0.05, against 0.41–0.48 for the S2-based models.
- **Caveat, very important for the report: the evaluation favours S2.** Sen1Floods11 hand labels are NoData under clouds, so the cloudy pixels where S2 fails are never scored. Chips with >5% label NoData (10 of 30 test chips; mean NoData is 17% on test and 12% on valid) actually score *higher* for every model (U-Net S1+S2 0.86 vs 0.75). This is consistent with the cloud-masked labels leaving the hard, cloudy parts out of the score (we can't confirm it without a cloud mask).
  - The S2 advantage measured here is therefore an upper bound, an "S2 when you can see the ground" result.
  - In a real event under monsoon cloud, which is the Indonesia case, S1 is the input that remains available.
  - Phase 7 should report S2 cloud cover for each event.
- One counter-example worth showing: on **Paraguay_913449**, S1 beats S2 by 0.33 IoU.

## RQ2: Which architecture works best: U-Net, DeepLabV3+ or SegFormer?
- **U-Net and SegFormer-B0 tie** (test 0.769 vs 0.769; the interval for the difference is centred on 0).
  - SegFormer does it with **3.7 M parameters vs 24.4 M** (6.6× fewer), trained in about the same time (≈5 min vs ≈7 min per run on a T4).
  - It is also the most stable model across seeds (test std 0.001).
- **DeepLabV3+ is slightly but consistently worse:** −0.015 on valid and −0.025 on test against U-Net, an interval that excludes 0 on both splits. Its recall is the lowest of the three (0.83). It is plausibly losing thin channels and small water bodies to its coarser output stride: it scores 0.35 on chips with <1% water, against 0.48 for U-Net.
- With 30 test chips we can't rank U-Net and SegFormer. The accurate statement is "comparable accuracy, SegFormer far smaller". A model to carry forward for Phase 7 is chosen below.

## Error themes (test, seeds pooled)
| Theme | Chips | U-Net S1 | U-Net S2 | U-Net S1+S2 | DeepLabV3+ | SegFormer |
|---|---|---|---|---|---|---|
| <1% water in chip | 9 | 0.05 | 0.41 | 0.48 | 0.35 | 0.36 |
| 1–10% water | 15 | 0.35 | 0.50 | 0.52 | 0.47 | 0.51 |
| >10% water | 5 | 0.61 | 0.81 | 0.80 | 0.78 | 0.80 |
| no permanent water (JRC ≤1%) | 23 | 0.29 | 0.69 | 0.68 | 0.64 | 0.70 |
| has permanent water | 7 | 0.79 | 0.87 | 0.87 | 0.85 | 0.84 |

The ">10% water" row covers 5 chips, but those chips hold most of the water pixels, which is why the overall IoU sits near that row.

- **Small, scattered water is the main failure mode.** Every model is weakest on chips that are mostly dry with a few flooded fields or thin channels: Paraguay, Ghana, Spain, Somalia and Sri Lanka all score below 0.6. Large, contiguous floods (Nigeria, USA, India) score 0.8–0.9.
- **Permanent water is easy, new flood water is harder.** Flood-only IoU is 0.03–0.06 below overall IoU for every model, and the drop is largest for S1 (−0.06). Rivers and lakes are the "free" part of the score.
- **Radar confusions (S1):** a large false-positive share on dry chips. Its precision is 0.71 against 0.87–0.90 for the S2 models, consistent with smooth dry surfaces (roads, sand, tarmac) and radar shadow looking like water.
- **Best epochs:**
  - E3, E5 and some E2 seeds were still improving near the 40-epoch cap (E3 best at epochs 33–34 on every seed). A longer schedule might add a little to the S2-based models.
  - E1 peaked at epochs 3–25 and stopped early.
  - This doesn't change any conclusion above, but it's worth stating as a limitation.
- **Data notes:**
  - Ghana_83483 (test) is 100% NoData, and two Ghana test chips contain no water at all. They add nothing to IoU, which is correct.
  - Per-country numbers are anecdotal (1–6 chips per country).

## Limitations
- **Small subset:** 30 valid and 30 test chips. The bootstrap intervals above are wide (about ±0.03), so differences under ~0.02 shouldn't be claimed.
- **Cloud bias:** label NoData under clouds favours optical input (see RQ1).
- **No held-out region:** the per-country breakdown stands in for the Bolivia split, which we did not use.
- **Fixed training budget:** all models share one recipe (AdamW 3e-4, cosine, 40 epochs, 256 px crops) with no per-architecture tuning.

## Carry forward to Phase 7 (Indonesia)
- **Model:** SegFormer-B0 or U-Net. They tie; SegFormer is smaller and steadier across seeds, U-Net is the more standard baseline to cite. Decide before Phase 7.
- **Input:** for the case study, an **S1-only** model is the operationally honest choice under monsoon cloud, with S1+S2 shown only where a cloud-free S2 scene exists. This is a judgment call for the write-up, not something the numbers above decide.

## Phase 7: Indonesia case study (Demak, Central Java, 2024)

**Event:** two breaches of the Wulan river embankment, on 8 Feb 2024 (rain from 5 Feb) and 17 Mar 2024. Each wave lasted about two weeks (Kompas). The affected sub-districts include Karanganyar, Gajah, Dempet, Wonosalam, Sayung and Mranggen.

**Setup:**
- **Area:** a 0.45° × 0.45° box (`[110.45, -7.15, 110.90, -6.70]`, 2,486 km², 5010 × 5010 px at 10 m) covering the regency. Config: `configs/indonesia_events.yaml`.
- **Radar:** Sentinel-1 GRD, descending relative orbit 76. Every pass is at 22:17 UTC, 05:17 WIB the next morning. Six dates: 28 Jan (before), 9 Feb (during), 21 Feb (receding, before wave 2), 16 Mar (wave 2: rain flood, the day before breach 2), 28 Mar (wave 2: 11 days after breach 2), 21 Apr (after).
- **Models:** the E1 U-Net (S1 only), a 3-seed ensemble, 512 px tiles with 64 px overlap. The E2 U-Net (S2 only), also 3 seeds, was used as a check on the optical dates.
- **Other layers:** JRC GSW seasonality ≥ 12 months marks permanent water. CHIRPS gives daily rain.
- **Areas:** cell areas on the sphere. All layers share one pixel grid.

Reproduce:
```
python -m src.gee.export_indonesia --event demak_2024 --s2 --jrc
```
Then run `notebooks/04_indonesia_case_study.ipynb` on Colab. Outputs go to `outputs/demak_2024/` (masks, change maps, CSVs) and the figures to `outputs/figures_Demak/`.

### Water extent per radar date (outside permanent water)

| Date (WIB) | Phase | Water (km²) | New vs 28 Jan (km²) | Rain in the previous 7 days (mm) |
|---|---|---|---|---|
| 28 Jan | before | 165.0 | – | 85 |
| 9 Feb | during (1 day after breach 1) | 187.3 | **87.9** | 169 |
| 21 Feb | receding | 123.0 | 42.2 | 36 |
| 16 Mar | wave 2: rain flood (day before breach 2) | 533.0 | 430.8 | 186 |
| 28 Mar | during (11 days after breach 2) | 370.6 | 286.0 | – |
| 21 Apr | after | 334.3 | 251.7 | – |

Figure: `demak_timeline.png`.

**Wave 1** (`demak_wave1_change.png`, 28 Jan → 9 Feb):
- **87.9 km² of new flood water.** It follows the Wulan river meanders (about 110.77–110.82°E) and spreads onto the plain to the south-east and south-west, where the breach would send it.
- 415.0 km² was permanent or already water, and 66.6 km² receded.
- By 21 Feb, 42 km² was still wet compared with 28 Jan, which fits the reported two-week duration.

**Wave 2** (rain flood on 16 Mar → 28 Mar, 11 days after breach 2):
- **Rain had already flooded the plain before the breach:** about 186 mm in the week to 16 Mar, and 431 km² more water than on 28 Jan.
- The change map against 16 Mar therefore shows only **74.0 km² of new water** from the breach, with 237.2 km² receding. The total for the wave is better read against 28 Jan: **286 km²** still wet 11 days after the breach.
- **No radar pass falls on the first days after the breach** (orbit 76 repeats every 12 days), so the wave-2 peak is not observed.

### Does the radar map agree with the optical one?

Each comparison uses the cloud-free part of an S2 scene, 1–7 days from the radar date (`demak_2024_s1_vs_s2_agreement.csv`, figure `demak_s1_vs_s2.png`).
- **Over the whole box:** radar against the S2 model gives IoU 0.60–0.81, and against a model-free NDWI > 0 it gives 0.54–0.77. These scores are inflated by the sea and permanent water, which every method gets right.
- **On land only (outside permanent water):** IoU **0.40–0.54** against the S2 model. That is about the E1 model's own Sen1Floods11 test IoU (0.52), so the model behaves in Demak roughly as it did on the benchmark.
- **The total water area agrees more closely than the pixels:** 5.5% vs 5.1% of clear land (9 vs 12 Feb), 3.0% vs 3.1% (21 vs 27 Feb), and 8.8% vs 8.8% (21 vs 22 Apr). **The km² estimates are more reliable than the exact flood outlines.**
- **23 Mar** (the clearest scene, 14% cloud): the S2 model, NDWI and both radar dates all show widespread water across the plain. The March flooding is real, not a radar artefact.

### Cloud cover (RQ1 in practice)

Figure: `demak_s2_cloud_cover.png`.
- **There was no usable optical scene for 28 Jan or 16 Mar.** Every S2 scene in those windows was more than 60% cloud.
- **The scenes that were usable were still partly cloudy:** 35% (12 Feb), 53% (27 Feb), 14% (23 Mar) and 28% (22 Apr).
- **Radar saw the whole area on all six dates** (0% NoData).
- An optical-only system would have missed both "before" baselines. This supports the S1-only choice under monsoon cloud.

### Limitations
- **No ground truth:** there are no hand labels for Demak. The S2 model and NDWI are references, not truth, and they are 1–7 days apart from the radar, so the water may have moved in between.
- **Flood or farmland:** wet rice fields and rain ponding look like flood water to radar. The "after" date (21 Apr) is still 252 km² above January for this reason, so "new water" overstates the area flooded by the breach alone.
- **One orbit, 12-day revisit:** the radar dates are fixed by the orbit, and the peak of each wave falls between passes. Peak extent is underestimated.
- **Domain shift:** E1 was trained on 100 Sen1Floods11 chips with no Indonesian examples. Its land IoU of 0.40–0.54 against optical is in line with its test score, but urban flooding (Sayung, Mranggen) is likely missed. Radar sees little water among buildings, because walls scatter the signal back (double bounce) and the water does not look dark.

## Phase 7b: flood susceptibility (predicting where it floods)

The maps above **detect** water that is already there. This extension **predicts** which places are likely to flood, from features that exist before any flood. Code: `src/gee/terrain.py` and `src/susceptibility.py`. Tests: `tests/test_susceptibility.py`.

**Features (30 m, the 10 m event grid coarsened 3×):**
- elevation and slope (Copernicus GLO-30 DEM, 2024 release);
- height above the nearest drainage and upstream area (MERIT Hydro), plus distance to the nearest river (upstream area ≥ 25 km²);
- historical water occurrence (JRC GSW, 1984–2021);
- the share of each ESA WorldCover 2021 class in the cell.

**Labels:**
- A 30 m cell is "flooded" in a wave when at least half of its 3×3 radar-model pixels are new water: wet on the flood date, dry on 28 Jan, and not JRC permanent water.
- Wave 1 uses 9 Feb.
- Wave 2 uses 16 Mar or 28 Mar, so it includes the rain flooding before the breach.
- Cells that were already water are ignored.
- Counts: wave 1 has 96,075 flooded and 2.15 M dry cells; wave 2 has 561,219 flooded and 1.69 M dry.

**Test design:**
- Train on **wave 1 only**, then score how well the map predicts **wave 2**.
- Use 3-fold spatial cross-validation on 6 × 6 blocks, dropping a 480 m buffer of training cells around each test fold.
- **Models:** logistic regression (baseline) and a small U-Net (ResNet-18, 4 levels, 64-cell patches, 3 seeds). Each is also trained **without the water-history feature** ("terrain only").
- **Metrics:** ROC AUC, average precision, and the share of flooded cells inside the 20% of land rated most at risk (a random map scores 20%).

**Results** (wave 1 → wave 2, held-out blocks, mean ± std over 3 folds; CNN seeds averaged within each fold):

| Model | Features | Wave 1 AUC | **Wave 2 AUC** | Wave 2 AP | Wave 2 in top 20% |
|---|---|---|---|---|---|
| Logistic regression | all | 0.780 ± 0.017 | **0.843 ± 0.018** | 0.532 | 44.6% |
| U-Net CNN | all | 0.798 ± 0.010 | **0.829 ± 0.006** | 0.567 | 44.0% |
| Logistic regression | terrain only | 0.777 ± 0.018 | **0.841 ± 0.020** | 0.532 | 44.2% |
| U-Net CNN | terrain only | 0.810 ± 0.018 | **0.833 ± 0.019** | 0.559 | 43.3% |
| Random map | | 0.500 | 0.500 | 0.250 | 20% |

- **It predicts the second flood well above chance.**
  - Trained only on wave 1, every model ranks wave-2 flooding with an AUC of about 0.83–0.84 in areas it never trained on.
  - The 20% of land it rates most at risk holds about 44% of wave-2 flooding, 2.2 times a random map.
  - With wave 2 flooding 25% of the land, a perfect ranking would hold 80%.
- **The CNN and logistic regression tie.**
  - On wave-2 AUC they are within the spread across folds.
  - The CNN is slightly better at ranking the flooded cells at the very top (AP 0.56–0.57 vs 0.53) and on held-out wave 1 (0.80–0.81 vs 0.78).
  - So the neighbourhood context the CNN sees adds little: on a flat coastal plain, flooding is mostly explained per cell.
- **The models aren't just remembering past water.**
  - Dropping the JRC water-history feature changes nothing measurable. Terrain, drainage and land cover alone carry the prediction.
- **What drives the risk (logistic regression, per standard deviation):**
  - Low elevation (−1.41) and low height above the river (−1.15) raise it. So does a history of water (+1.06), when that feature is included.
  - Built-up land (−0.73) and trees (−0.66) lower it.
  - Full list: `logreg_coefficients.csv`.
- **Wave 2 is easier to predict than wave 1** (AUC 0.83–0.84 vs 0.78–0.81). Wave 2 was larger and rain-driven, so it filled the low ground more completely than the breach-only first wave.
- **The maps** (`demak_2024_susceptibility_{cnn,logreg}.tif`) are trained on all of wave 1, so their own match to wave 2 (AUC 0.85–0.87 over the whole box) is only a temporal check. The cross-validated numbers above are the ones to report.

**Limitations:**
- **Susceptibility only:** this says *where*, not *when*. Forecasting timing would need rain forecasts and river gauges across many events.
- **Noisy labels:** the labels are the radar model's output (land IoU about 0.5 against optical), so its errors become label noise.
- **Mixed causes in wave 2:** wave 2 mixes rain flooding with the breach.
- **One event:** both waves come from one river in one season. This tests transfer in time, not to other places. Jakarta 2020 would be the next test.

## Phase 7c: second case study (South Kalimantan, January 2021)

**Event:** widely described as the province's worst flood in decades.
- **Cause:** prolonged heavy rain, overflowing rivers (Martapura, Riam Kiwa) and a spring tide.
- **Extent:** 11 of the 13 regencies and cities flooded, peaking around 10–19 January 2021, with water up to 2–3 m in places.
- **Hardest hit:** Banjarmasin, Banjar Regency, Tanah Laut, Banjarbaru and Hulu Sungai Tengah.
- **Sources:** Wikipedia; ReliefWeb sitrep 4 (21 Jan 2021); IOP Conf. Ser. EES 1127 012008.

The radar data matches the reports, which is how the event was first found:
- **Timing:** Sentinel-1 track 105 shows new water between the 9 Jan pass, just before the reported start, and the 21 Jan pass, inside the peak. CHIRPS puts the heaviest rain at 13–15 Jan (about 147 mm).
- **Where:** the new water follows the Martapura river and its Riam Kiwa tributary.
- **Coverage:** the box covers three of the five hardest-hit areas (Banjarmasin, Martapura in Banjar Regency, Banjarbaru) and the northern edge of Tanah Laut. Hulu Sungai Tengah is outside it.

**Setup:**
- **Area:** a 0.45° box (`[114.47, -3.62, 114.92, -3.17]`, 2,500 km², same size and grid rules as Demak).
- **Radar:** only Sentinel-1A covered the area then, so one pass every 12 days on track 105 (22:00 UTC, 06:00 WITA the next day). Four dates: 9 Jan (before), 21 Jan (during), 2 Feb (receding), 26 Feb (after).
- **Optical:** the only usable S2 scene is 24 Feb (44% cloud). The 10 Jan scene covered 1% of the box, and there was none under 60% cloud during the flood.
- **Data:** everything was downloaded straight to the laptop with `python -m src.gee.export_indonesia --event kalsel_2021 --s2 --jrc --local`.
- **Pipeline:** `python scripts/run_case_study.py --event kalsel_2021` (same steps as notebook 04). Outputs are in `outputs/kalsel_2021/`.

| Date (WITA) | Phase | Water outside permanent (km²) | New vs 9 Jan (km²) | Rain, previous 7 days (mm) |
|---|---|---|---|---|
| 9 Jan | before | 464.0 | – | 87 |
| 21 Jan | during | 716.7 | **264.7** | 129 |
| 2 Feb | receding | 541.8 | 119.6 | 130 |
| 26 Feb | after | 472.3 | 104.4 | 104 |

- **About 265 km² of new flood water** by 21 Jan. It spreads along the Martapura river and over the low ground north-east of Banjarmasin. 120 km² of it was still wet on 2 Feb.
- **Wet-season baseline:** the "before" date already holds 464 km² of water outside permanent water bodies (wet season, swamp and paddy). So the new-water figure measures this flood against an already wet landscape, not a dry one.
- **Radar vs optical (24 vs 26 Feb, clear land only):** IoU 0.46 against the S2 model and 0.49 against NDWI. Water covers 25.1% (radar) vs 21.3% (optical) of the clear land. That is in line with Demak (0.40–0.54) and with E1's test IoU (0.52).

### Does the Demak susceptibility model work in South Kalimantan?

Train on all of Demak wave 1, then predict South Kalimantan with no retraining. The South Kalimantan features are standardized with Demak's statistics. Score every labelled cell against the radar flood map: 288,243 flooded and 1.79 M dry 30 m cells, so 14% flooded.

Command: `python -m src.susceptibility --transfer-to kalsel_2021`. Outputs are in `outputs/kalsel_2021/susceptibility_transfer/`.

| Model (trained on Demak) | Features | AUC on South Kalimantan | AP | Flooding in the top 20% |
|---|---|---|---|---|
| Logistic regression | all | **0.834** | 0.35 | **52%** |
| Logistic regression | terrain only | **0.844** | 0.38 | **55%** |
| U-Net CNN (3 seeds) | all | 0.765 ± 0.019 | 0.27 | 39% |
| U-Net CNN (3 seeds) | terrain only | 0.716 ± 0.041 | 0.23 | 33% |
| Random map | | 0.500 | 0.14 | 20% |

- **The simple model carries over to a new island.** Trained only on Demak, logistic regression ranks South Kalimantan's flooding about as well as it ranked Demak's own held-out areas (AUC 0.83–0.84 in both). The 20% of land it rates most at risk holds over half the flooding, 2.6 times a random map.
- **The CNN carries over worse** (0.72–0.77, and it varies by seed), although it tied in Demak. It seems to learn Demak-specific spatial patterns: river shapes and the coastline. These don't exist on the Barito plain, while "low ground near a river floods" does.
  - **This is a useful negative result for the deep learning question:** with one training event, the extra capacity overfits the place.
  - **The fix would be training data from more events,** not a bigger model.
- **Water history adds nothing even here:** terrain-only logistic regression is as good or slightly better (0.844 vs 0.834).
- **Caveats:**
  - These are still two events.
  - The labels are radar-model output.
  - The 9 Jan baseline is one day before the reported start, after a wet week (87 mm), so some early water may already be in it. That makes 265 km² a lower bound.

## Phase 7d: Central and West Kalimantan (late 2021)

Both events were found with the radar first, then checked with the same pipeline (`export_indonesia --local`, `scripts/run_case_study.py`, `src.susceptibility --transfer-to`). **Their dates are radar-derived and not yet checked against reports** (`verified: false`). Optical scenes covering under half the box are now skipped automatically (`MIN_S2_COVERAGE`).

**Central Kalimantan, Kahayan river, November 2021** (`kalteng_2021`):
- **Area and passes:** a 0.45° box from Palangka Raya down the Kahayan, on track 3 (05:08 WIB). The passes are 17 Oct (before), 10 Nov, 22 Nov (during), 4 Dec and 28 Dec.
- **About 106 km² of new flood water** by 22 Nov, in a broad, continuous band along the Kahayan floodplain. About half of it (53 km²) remained on 4 Dec. This is a clean case.
- **Radar vs optical:** on 6 vs 10 Nov (18% cloud), land IoU 0.50 with water shares of 3.4% vs 2.6%. On 21 vs 22 Nov only a quarter of the scene was clear, and IoU is 0.27, so that comparison is weak.

**West Kalimantan, Sintang, October–November 2021** (`kalbar_2021`): **the hard case.**
- **Area and passes:** a 0.45° box on the Kapuas–Melawi confluence, on track 76 (05:15 WIB). The passes are 28 Sep (before), 22 Oct, 3 Nov (during), 15 Nov and 9 Dec.
- **Radar sees only fragments:**
  - about 53 km² of new water on 3 Nov and 56 km² on 15 Nov, in patches along the riverbanks;
  - it misses water under the riverside forest and in Sintang town;
  - the timing still fits a month-long flood (back to 14 km² by 9 Dec).
- **Radar vs optical** (23 vs 22 Oct, before the main flood): land IoU 0.37, the lowest of the four events, although the water shares match (1.4% vs 1.5%).
- **On the website** it is marked as a hard case. Its km² figures are a lower bound.

### Susceptibility transfer: Demak → three Kalimantan floods

Same models (trained on all of Demak wave 1), no retraining. Each event is scored against its own radar flood map.

| Event | Flooded (radar) | LogReg AUC | LogReg top 20% | CNN AUC (3 seeds) | CNN top 20% |
|---|---|---|---|---|---|
| South Kalimantan 2021 | 259 km² (14%) | 0.834 | 52% | 0.765 ± 0.019 | 39% |
| Central Kalimantan 2021 | 105 km² (4%) | **0.958** | **94%** | 0.891 ± 0.019 | 76% |
| West Kalimantan 2021 (hard) | 51 km² (2%) | 0.898 | 80% | 0.872 ± 0.019 | 78% |
| Demak, held-out areas (reference) | | 0.843 | 45% | 0.829 | 44% |
| Random map | | 0.500 | 20% | 0.500 | 20% |

- **A model trained on one Javanese flood predicts where three Kalimantan floods went:** AUC 0.83–0.96 for logistic regression, never below the within-Demak score.
  - This holds for a peat lowland, a river floodplain and a forested valley.
  - The terrain-only versions are within 0.01 of these, so this is not just water history.
- **Logistic regression beats the CNN on all three** (by 0.03–0.07 AUC). It confirms the South Kalimantan result: with one training event, the CNN learns Demak-specific spatial patterns that don't carry over, while the per-cell rule ("low ground near a river floods") does.
  - For a deep learning project this is the honest conclusion.
  - The CNN would need several training events to pay off.
- **High scores partly reflect easy cases.** Where flooding covers only 2–4% of the land and hugs one river (Central, West), "low and near the river" ranks it almost perfectly. For West Kalimantan the score is also only measured on the water radar could see.
  - The average-precision values (0.18–0.62, against base rates of 2–14%) are the stricter view.

## Phase 7e: the main potential map is an ensemble (CNN + logistic regression)

The main susceptibility model (trained on Demak wave 1 only, terrain-only features) was run on six test floods with the
"Test a new area" pipeline (`src/region.py`). The CNN (3 seeds) and the logistic regression (LR) were then combined by
**rank average**: each map becomes a percentile rank first, because their probabilities are on different scales. No
retraining is involved. The weight is `ENSEMBLE_CNN_WEIGHT` in `src/susceptibility.py`, and `MAIN_MAP` there selects
which map the website treats as the main one.

AUC for each map, with the 50/50 ensemble as used by the pipeline (ranks over all valid cells):

| Test flood | Flooded 30 m cells | CNN | LR | Ensemble 50/50 |
|---|---|---|---|---|
| Demak wave 2, 28 Mar 2024 (vs 28 Jan) | 318,290 | 0.807 | 0.795 | **0.812** |
| Demak wave 2, 16 Mar 2024 (rain flood) | 481,147 | 0.878 | 0.844 | **0.880** |
| Cirebon, Jan 2025 | 210,841 | 0.808 | 0.824 | **0.843** |
| Cirebon, Dec 2025 (17 Dec) | 44,981 | 0.735 | **0.853** | 0.852 |
| Karawang, Feb 2021 | 435,686 | 0.817 | 0.829 | **0.864** |
| Pekalongan, Feb 2021 (hard case) | 36,539 | **0.876** | 0.837 | 0.865 |
| Mean | | 0.820 | 0.830 | **0.853** |

- **Why 50/50:** a first test ranked the two maps only over the scored cells and compared 50/50 with 70/30 (CNN/LR).
  - 50/50 had the higher mean AUC (0.851 vs 0.839).
  - It was the most stable: its lowest AUC was 0.810, and it was never more than 0.014 below the better single model.
    For 70/30 these were 0.786 and 0.067, and for the CNN alone 0.735 and 0.118.
  - In the pipeline version above, the lowest is 0.812 and the largest gap 0.011 (Pekalongan). Cirebon Dec (0.852 vs
    0.839) and Pekalongan (0.865 vs 0.873) moved the most between the two versions.
- **Where the ensemble beats both maps:** Cirebon Jan (+0.019 over LR) and Karawang (+0.035 over LR). Elsewhere it
  stays within about 0.01 of the better map. The CNN alone was stronger in Demak and Pekalongan, the LR in Cirebon and
  Karawang.
- **A Cirebon-specific variant** (report only): the CNN trained on Cirebon January 2025 plus the Demak LR, 50/50.
  - On Cirebon December 2025 it scores AUC 0.879 on all flooding.
  - On new flooding (not flooded in January) it scores 0.855, against 0.835 for that CNN alone and 0.843 for the
    Demak LR. The ensemble of the main model alone scores 0.852 on all flooding.
  - Of the top-20% cells that stayed dry in January, 15.5% flooded in December, against 2.6% by chance.

**Caveats:**
- One flood event per area (Demak's two dates are the same wave), so a mean over six runs is thin evidence.
- Differences under about 0.02 AUC can't be claimed. Most of the gaps between the ensemble and the better single map
  are of that size.
- The labels are the radar model's output and include rice-paddy water (73–95% of the new water falls on cropland, depending on the area).
- Cirebon December and Pekalongan have fewer than 50,000 flooded cells, so their numbers are noisy.

## Phase 7f: Perbaikan CNN (can the CNN be fixed?) — the main model stays

The CNN potential map loses badly to the logistic regression on some floods (Cirebon Dec 2025: AUC 0.735 vs 0.853).
`python -m src.cnn_fix` diagnoses why and tests five fixes. Outputs, models and figures are in
`outputs/susceptibility_experiments/cnn_fix/` (not committed).

**Setup.**
- Scores use the website's prediction (tile 512, overlap 128). Step 0 reproduced the website's AUCs for the six tests
  exactly, and Indramayu without cropland gives 0.856 / 0.873 / 0.882 (CNN / LR / ensemble), as in its `region.json`.
- The 0.839 sometimes quoted for the Cirebon Dec ensemble comes from the first ensemble test, which ranked the maps
  only over the scored cells. The website ranks over all valid cells and gets 0.852, which is the reference here.
- All new models were trained on Demak wave 1 only: terrain only, the main model's standardization, the same small
  U-Net and training recipe, seeds 42 / 0 / 1.
- Settings were chosen only by 3-fold spatial CV inside Demak wave 1 (seed 42, held-out wave-1 AUC). For the residual
  and distillation models, the frozen LR in the CV was trained on the same training folds.
  - Residual L2: 0.01 → 0.809, **0.1 → 0.835**, 1 → 0.815.
  - Distillation λ: 0.1 → 0.811, **0.5 → 0.821**, 1 → 0.801.
  - Augmentation: 0.825. Plain CNN: 0.823.

**Diagnosis.**
- "CNN-missed" cells (flooded, LR rank in the top 20%, CNN rank below 50%) are rare: 0–1% of the flooded cells
  everywhere except Karawang (24,039 cells, 22 km², 6%).
- The CNN's deficit is a ranking problem, not missed floods:
  - It puts many flooded cells only in the middle (rank 50–80% while the LR has them in its top 20%): 46% of the
    flooded cells in Cirebon Dec, 36% in Cirebon Jan, 23–26% in Demak and Karawang.
  - It fills its own top 20% with dry land the LR ranks low (LR rank below 50%): 28% of the CNN's top 20% in Cirebon
    Dec, 24% in Karawang, 15% in Cirebon Jan, 2–8% elsewhere.
- Those over-rated dry cells are flat, low cropland **far from rivers**: median 5.0 km in Cirebon Dec and Jan and 3.5 km
  in Karawang, against 0.8–1.3 km for the flooded cells.
- In Demak the breach water spread over the whole plain, so the CNN learned "flat, low rice land = flood" and gave
  little weight to the river. It has learned Demak's flood pattern too closely (Demak overfit). Two other causes were
  ruled out:
  - **Out of the training range:** only 1–2% of the near-missed cells have a feature outside Demak's p1–p99, fewer
    than the cells both models caught (9–15%).
  - **Tile edges:** near-missed cells are as far from tile edges as the other flooded cells (median 110–150 cells).
  - The CNN probabilities are not saturated either: under 2% of the cells score above 0.9.

**Results** (AUC; the mean and minimum are over the first six tests; Indramayu is scored without cropland and is only a
comparison):

| Version | Demak 28 Mar | Demak 16 Mar | Cirebon Jan | Cirebon Dec | Karawang | Pekalongan | Indramayu | Mean (6) | Min (6) |
|---|---|---|---|---|---|---|---|---|---|
| CNN | 0.807 | 0.878 | 0.808 | 0.735 | 0.817 | 0.876 | 0.856 | 0.820 | 0.735 |
| Logistic regression | 0.795 | 0.844 | 0.824 | 0.853 | 0.829 | 0.837 | 0.873 | 0.830 | 0.795 |
| **Ensemble 50/50 (main)** | 0.812 | 0.880 | 0.843 | 0.852 | 0.864 | 0.865 | 0.882 | **0.853** | 0.812 |
| a overlap 50% | 0.806 | 0.878 | 0.807 | 0.732 | 0.817 | 0.881 | 0.855 | 0.820 | 0.732 |
| b residual (LR + CNN correction) | 0.834 | 0.889 | 0.804 | 0.680 | 0.773 | 0.878 | 0.882 | 0.810 | 0.680 |
| ensemble(b + LR) | 0.819 | 0.877 | 0.836 | 0.819 | 0.825 | 0.859 | 0.885 | 0.839 | 0.819 |
| c max rank | 0.811 | 0.877 | 0.824 | 0.853 | 0.841 | 0.837 | 0.871 | 0.841 | 0.811 |
| d augmentation | 0.818 | 0.879 | 0.798 | 0.692 | 0.769 | 0.871 | 0.864 | 0.804 | 0.692 |
| ensemble(d + LR) | 0.819 | 0.883 | 0.843 | 0.841 | 0.843 | 0.868 | 0.887 | 0.849 | 0.819 |
| e distillation | 0.822 | 0.873 | 0.839 | 0.803 | 0.831 | 0.852 | 0.879 | 0.837 | 0.803 |
| ensemble(e + LR) | 0.811 | 0.864 | 0.836 | 0.837 | 0.836 | 0.847 | 0.882 | 0.839 | 0.811 |

Other metrics:

| Version | Top 20% mean (min) | Top 10% mean | AP mean | CNN-missed cells now in the top 20% |
|---|---|---|---|---|
| CNN | 0.477 (0.349) | 0.287 | 0.353 | 0% |
| Logistic regression | 0.520 (0.403) | 0.287 | 0.334 | 100% |
| **Ensemble 50/50 (main)** | **0.559** (0.451) | **0.323** | **0.382** | 16% |
| a overlap | 0.479 (0.346) | 0.290 | 0.355 | 0% |
| b residual | 0.456 (0.197) | 0.254 | 0.341 | 23% |
| ensemble(b + LR) | 0.531 (0.451) | 0.285 | 0.351 | 55% |
| c max rank | 0.544 (0.454) | 0.308 | 0.361 | 80% |
| d augmentation | 0.441 (0.238) | 0.257 | 0.342 | 0% |
| ensemble(d + LR) | 0.557 (0.475) | 0.312 | 0.376 | 16% |
| e distillation | 0.527 (0.466) | 0.283 | 0.351 | 22% |
| ensemble(e + LR) | 0.531 (0.441) | 0.288 | 0.346 | 46% |

- **The overlap prediction (a)** changes the mean AUC by +0.0002, so the residual model was also scored with it
  ("b residual (overlap)": 0.808; with LR: 0.839). Neither version changes the conclusion.
- **The residual model (b)** is the best model inside Demak (0.834 and 0.889) but the worst on the new places (Cirebon
  Dec 0.680, Karawang 0.773). The CNN correction learns Demak's pattern on top of the LR and drags it away from what
  transfers. This is the same overfitting the diagnosis found.
- **Distillation (e)** is the best single CNN on the new places (Cirebon Dec 0.735 → 0.803, Karawang 0.817 → 0.831) and
  has the highest single-CNN minimum (0.803). It is still below the ensemble.
- **Max rank (c)** puts most of the CNN-missed cells back in the top 20% (80%), but its mean AUC (0.841) and top 20%
  (0.544) are below the ensemble.

**Decision** (rule fixed before the results):
- The candidate is the version with the highest mean AUC over the six tests, other than the main model:
  ensemble(d + LR), 0.849.
- Its mean AUC is 0.003 **below** the main ensemble, Karawang drops by 0.021 (more than 0.02), and its mean top 20% drops
  by 0.002. It fails all three conditions.
- **The main model stays** (Ensemble 50/50 of the CNN and the LR in `outputs/susceptibility_model/`). Nothing on the
  website changed.

**Caveats:**
- One flood per area, so differences under about 0.02 AUC can't be claimed. The gains of d and e inside Demak are of
  that size.
- The labels include rice-paddy water.

## Phase 7g: history rule — Cirebon Dec 2025 uses Cirebon's own model

An area with an earlier flood on record is predicted by a model trained only on that earlier flood. Demak wave 2
already follows this rule, since the main model was trained on Demak wave 1. Cirebon Dec 2025 now does too:
- `data/regions/cirebon_2025_12/region.json` has `history_model`: `train_cirebon`, the CNN (3 seeds, 0/1/2) and the
  logistic regression trained only on the Cirebon January 2025 flood. Both are terrain only and standardized on
  Cirebon January; no other area is used.
- Its main map is their Ensemble 50/50 (rank average), shown as "main model: Cirebon history (Jan 2025)".
- The general model (Demak wave 1) is scored beside it as "General model (Demak)".
- No other region changed. The six-test tables above (Phase 7e, 7f) are still the general model in every area,
  Cirebon Dec included.

**"Test a new area", Cirebon Dec 2025** (all flooding: 44,981 flooded cells of 1,065,145 scored, 30 m):

| Model | AUC | Top 20% | AP |
|---|---|---|---|
| **Ensemble 50/50 · Cirebon history (Jan 2025), main** | **0.872** | **72.6%** | **0.301** |
| CNN (3 seeds) · Cirebon history | 0.868 | 72.8% | 0.276 |
| Logistic regression · Cirebon history | 0.853 | 67.5% | 0.259 |
| General model (Demak): Ensemble 50/50 | 0.852 | 70.2% | 0.180 |
| General model (Demak): CNN | 0.735 | 34.9% | 0.076 |
| General model (Demak): logistic regression | 0.853 | 70.7% | 0.169 |
| Random map | 0.500 | 20% | 0.042 |

**"Did it predict new places…", tab Cirebon 2025** (the same labels; repeated = also flooded in January):

| Flooding | Model | AUC | Top 20% | Top 10% | AP |
|---|---|---|---|---|---|
| All (44,981 cells, 40 km²) | **Ensemble · Cirebon history** | **0.872** | 72.6% | 54.3% | 0.301 |
| | CNN · Cirebon history | 0.868 | 72.8% | 50.7% | 0.276 |
| | LR · Cirebon history | 0.853 | 67.5% | 50.2% | 0.259 |
| | Memorizer (January flood map) | 0.639 | 46.4% | 23.6% | 0.069 |
| | General model (Demak): Ensemble | 0.852 | 70.2% | 43.9% | 0.180 |
| Repeated (20,700 cells, 18 km²) | **Ensemble · Cirebon history** | **0.908** | 84.3% | 66.3% | 0.190 |
| | CNN · Cirebon history | 0.907 | 85.2% | 63.5% | 0.191 |
| | LR · Cirebon history | 0.885 | 77.0% | 58.2% | 0.153 |
| | Memorizer | 0.908 | 100.0% | 50.1% | 0.100 |
| | General model (Demak): Ensemble | 0.860 | 73.2% | 43.1% | 0.077 |
| New (24,281 cells, 22 km²) | **Ensemble · Cirebon history** | **0.841** | 65.8% | 49.2% | 0.195 |
| | CNN · Cirebon history | 0.835 | 65.8% | 44.5% | 0.155 |
| | LR · Cirebon history | 0.826 | 61.5% | 47.1% | 0.165 |
| | Memorizer | 0.408 | 2.6% | 0.0% | 0.023 |
| | General model (Demak): Ensemble | 0.846 | 70.8% | 49.4% | 0.129 |

- **Cards:** in the top 20% zone of the history ensemble, 45.0% of the area stayed dry in January. Of those dry cells,
  14.8% flooded in December, against 2.6% by chance. In the top 10% zone the figure is 23.6%.
- **All flooding:** the history model is ahead of the general one (ensemble AUC 0.872 vs 0.852, AP 0.301 vs 0.180),
  mostly on the places that flooded again (0.908 vs 0.860).
- **New flooding:** the two are level (0.841 vs 0.846). The history model knows where January flooded, which does not
  help with places that were dry then.

**Caveats:**
- The signal is weak: 44,981 flooded cells, about 40 km².
- January (ascending 25) and December (descending 149) come from different orbits.
- The labels include rice-paddy water.
- Differences under about 0.02 AUC can't be claimed. That covers the new-flooding comparison and the CNN vs ensemble
  gap.
- Fish ponds and swamp: 31% of the December flood cells fall on fish ponds or swamp. That is above the 30% limit set
  later for new areas in the combined model (Phase 8), so Cirebon Dec was left out of that model and its results here
  are read with care. The web shows this note on the Cirebon Dec region and on the Cirebon panel tab (ID/EN). The
  history model and the numbers above are unchanged.

## Phase 8: combined model of eight Java areas (leave-one-region-out)

**Question:** does one model trained on many flood areas predict an unseen area better than the main model, which
was trained on Demak wave 1 only? All rules, settings and the decision rule were fixed before any result
(src/multi_region.py, outputs/susceptibility_experiments/).

**Areas (8, 15 events).** Kept by the fixed drop rules (≥ 500 flooded 30 m cells, irrigation check, ≤ 30% of
flooded cells on fish ponds or swamp):

- Demak (wave 1, 28 Mar, 16 Mar test only), Cirebon (Jan 2025), Karawang (Feb 2021), Pekalongan (Feb 2021);
- new: Subang (Feb 2021, Jan 2026), Pati (Mar 2023, Jan 2026), Grobogan (Mar 2025, Feb 2026), Serang (Jan 2026).

Dropped: Cirebon Dec 2025 (31% of flooded cells on ponds/swamp), Gresik (ponds > 30% in every event), Bojonegoro
(no radar pass covering the box near the flood), Bekasi (no box fits between DKI + 2 km and Karawang). Kendal,
Brebes and Ngawi/Madiun missed the 19:00 deadline and were kept apart as a final holdout (below).

**Settings.** Terrain only (14 features); training labels without cropland cells, scoring on the standard labels
(the website's) and, extra, without cropland; balanced sampling per area, then per event; 1,200 steps (the
pilot's validation loss was not clearly still falling, so steps were not doubled); validation on spatial blocks
of the training areas only (480 m buffer); standardization per fold; CNN seeds 0, 1, 2; logistic regression
(RL) with balanced weights; Ensemble 50/50 rank average; MLP 14 → 64 → 64 → 1 per pixel (same features as the
CNN). Metrics are averaged per event, then per area with equal weight.

### E1: leave-one-region-out (AUC, standard labels)

| Area (test) | Ensemble LORO | Ensemble Demak w1 | Diff | CNN LORO (seed range) | RL LORO | MLP LORO | Ensemble, rice labels |
|---|---|---|---|---|---|---|---|
| Cirebon | 0.851 | 0.843 | +0.008 | 0.847 (0.842–0.846) | 0.835 | 0.839 | 0.855 |
| Karawang | 0.847 | 0.864 | -0.017 | 0.859 (0.840–0.858) | 0.794 | 0.841 | 0.834 |
| Pekalongan | 0.868 | 0.865 | +0.003 | 0.883 (0.849–0.885) | 0.836 | 0.860 | 0.882 |
| Subang | 0.866 | 0.848 | +0.018 | 0.852 (0.831–0.857) | 0.846 | 0.853 | 0.872 |
| Pati | 0.950 | 0.958 | -0.008 | 0.965 (0.947–0.968) | 0.920 | 0.937 | 0.962 |
| Grobogan | 0.886 | 0.829 | +0.057 | 0.837 (0.764–0.862) | 0.890 | 0.891 | 0.898 |
| Serang | 0.885 | 0.867 | +0.018 | 0.885 (0.871–0.889) | 0.857 | 0.870 | 0.883 |
| Demak | 0.816 | 0.850 | -0.035 | 0.826 (0.812–0.828) | 0.793 | 0.803 | 0.813 |
| **Mean of 7 (no Demak)** | **0.879** | **0.867** | **+0.011** | 0.876 | 0.854 | 0.870 | 0.884 |

Mean over the 7 areas other than Demak: top 20% capture 68.9% (combined Ensemble) vs 65.8% (Demak w1), top 10%
45.6% vs 46.2%, AP 0.314 vs 0.327.

Demak is reported apart: its rows include wave 1, which the main model was trained on. On the held-out Demak
waves alone, the combined Ensemble scored 0.809 vs 0.812 (28 Mar) and 0.858 vs 0.880 (16 Mar).

**Decision rule (fixed in advance).**

| Condition | Result | Pass |
|---|---|---|
| Mean Ensemble AUC gain ≥ 0.01 | +0.011 | yes |
| Paired bootstrap over areas (10,000 resamples, seed 12345): 95% CI lower bound > 0 | −0.003 (CI −0.003 to +0.029) | **no** |
| At most one area drops > 0.02, none > 0.04 | largest drop −0.017 (Karawang) | yes |
| Mean top 20% does not drop | 68.9% vs 65.8% | yes |

**The website keeps the Demak wave 1 model.** The combined models are saved (loro_<area>/, train_all_regions/)
and used only for the four new areas in "Test a new area", each with the LORO model that never saw it.

Other comparisons (paired bootstrap over the 7 areas):
- CNN vs MLP: +0.005 (CI −0.016 to +0.020). The CNN's spatial context adds little over a per-pixel model.
- CNN vs RL: +0.021 (CI −0.007 to +0.046).
- Ensemble trained with rice labels vs without: +0.005 (CI −0.002 to +0.011).
- Grobogan is the one big gain (+0.057). The Demak CNN fails there (0.699), and every combined model does better.

### E2: learning curve (CNN seed 0, RL, their Ensemble; mean over the 7 areas)

| Training areas (k) | CNN | RL | Ensemble | CNN − RL |
|---|---|---|---|---|
| 1 (2 random combinations) | 0.855 | 0.852 | 0.867 | +0.003 |
| 3 (2 random combinations) | 0.859 | 0.860 | 0.874 | −0.000 |
| 7 (all others = E1) | 0.868 | 0.854 | 0.874 | +0.014 |

The middle k was dropped to fit the time limit (decided before any result). More areas help the CNN, and the gap
to the regression widens from 0.003 to 0.014. The regression stays flat. The Ensemble gains mostly from one to
three areas. Chart: outputs/susceptibility_experiments/learning_curve/learning_curve_{en,id}.png (on the website
in "More findings").

### E3: local transfer learning (areas with two kept events)

The LORO model without the area, fine-tuned on the area's first flood (CNN, learning rate 10× smaller, best step
picked on validation blocks inside the first flood; RL retrained with the first flood added), was tested on the
second flood. It was compared with (1) the local history model (trained on the first flood only; Demak = the main
model), (2) LORO alone and (4) the memorizer (first-flood map used as the score). Ensemble AUC:

| Area (first → second) | Subset | (1) Local history | (2) LORO | (3) LORO + fine-tune | (4) Memorizer |
|---|---|---|---|---|---|
| Demak (w1 → 28 Mar) | all | **0.812** | 0.809 | 0.798 | 0.558 |
| | new | 0.799 | **0.806** | 0.793 | 0.487 |
| Subang (Feb 2021 → Jan 2026) | all | **0.860** | 0.849 | 0.852 | 0.617 |
| | new | **0.837** | 0.831 | 0.833 | 0.478 |
| Pati (Mar 2023 → Jan 2026) | all | **0.973** | 0.956 | 0.950 | 0.614 |
| | new | **0.969** | 0.954 | 0.947 | 0.498 |
| Grobogan (Mar 2025 → Feb 2026) | all | **0.907** | 0.869 | 0.892 | 0.595 |
| | new | **0.897** | 0.860 | 0.883 | 0.493 |

- The area's own earlier flood is the best teacher in all four areas, also on new flooding (except Demak, where all
  three are within 0.013).
- Fine-tuning helps the LORO model where it was weak (Grobogan +0.023, Subang +0.003) and hurts where it was
  already good (Demak −0.011, Pati −0.006). It never reaches the local history model + 0.01, so the history rule
  stays as it is (no switch to "LORO + fine-tune").
- Grobogan's second flood is small (14,240 cells), so its numbers are noisy.
- A bug was found and fixed before these numbers: fine-tuning first changed the LORO model in place, so "LORO
  alone" was scored with the tuned model. train() now copies the starting model, with a test.

### Uji akhir (holdout): Brebes and Ngawi/Madiun

These areas were downloaded and labelled only after E1–E3 and the all-regions model were finished. They were never
used for training, validation, standardization or picking any setting. The all-regions model
(train_all_regions/, all 8 areas) was scored against the main model (Ensemble Demak w1). Cells are
AUC / top 20% / AP. "Lowland" = valid cells with HAND ≤ 15 m (harder: the easy hill cells are left out).

- Kendal was dropped. Feb 2026 had 39% of its flooded cells on ponds/swamp. Jan 2025 passed the fixed rules, but
  its signal stayed doubtful: low-lying water with VH < −20 dB fell from 5.7% before to 4.8% at the flood pass, and
  it has only 12,324 flooded cells.
- Brebes Jan 2025 and Ngawi/Madiun Mar 2024 were dropped at screening (the passes cover 27% and 8% of the box).

| Event | Labels | Flooded cells | Ensemble (all areas) | CNN (all areas) | RL (all areas) | MLP (all areas) | Ensemble Demak w1 (main) |
|---|---|---|---|---|---|---|---|
| brebes_2024_02 | standard | 53,987 | 0.854 / 67.9% / 0.153 | 0.867 / 71.9% / 0.165 | 0.829 / 64.6% / 0.133 | 0.843 / 67.0% / 0.154 | 0.851 / 71.3% / 0.161 |
| brebes_2024_02 | lowland | 53,987 | 0.820 / 61.8% / 0.153 | 0.836 / 65.8% / 0.165 | 0.791 / 58.1% / 0.133 | 0.808 / 61.8% / 0.155 | 0.819 / 63.7% / 0.161 |
| ngawi_madiun_2019_03 | standard | 24,939 | 0.884 / 82.4% / 0.084 | 0.903 / 85.0% / 0.184 | 0.846 / 70.0% / 0.055 | 0.857 / 69.8% / 0.074 | 0.824 / 64.5% / 0.115 |
| ngawi_madiun_2019_03 | lowland | 24,939 | 0.832 / 68.2% / 0.084 | 0.862 / 76.1% / 0.184 | 0.782 / 58.3% / 0.055 | 0.797 / 62.0% / 0.074 | 0.769 / 57.2% / 0.116 |
| ngawi_madiun_2025_03 | standard | 51,324 | 0.913 / 91.6% / 0.116 | 0.906 / 89.7% / 0.108 | 0.901 / 90.5% / 0.101 | 0.911 / 91.5% / 0.113 | 0.799 / 60.2% / 0.096 |
| ngawi_madiun_2025_03 | lowland | 51,324 | 0.874 / 80.5% / 0.116 | 0.863 / 78.8% / 0.108 | 0.858 / 79.7% / 0.101 | 0.872 / 83.2% / 0.113 | 0.738 / 53.6% / 0.098 |
| **Mean of 2 areas** | standard | | 0.876 / 77.4% | 0.886 / 79.6% | 0.851 / 72.4% | 0.863 / 73.8% | 0.832 / 66.8% |
| **Mean of 2 areas** | lowland | | 0.837 / 68.1% | 0.849 / 71.6% | 0.806 / 63.5% | 0.821 / 67.2% | 0.786 / 59.5% |
| **Mean of 2 areas** | nocrop | | 0.939 / 90.4% | 0.945 / 93.1% | 0.895 / 84.6% | 0.905 / 86.2% | 0.909 / 84.6% |

- On both holdout areas the all-regions Ensemble is at or above the main model: Brebes +0.003 (level), Ngawi/Madiun
  +0.06 and +0.11.
- Ngawi/Madiun is hilly inland land, unlike Demak. There the Demak CNN fails (0.69 and 0.60), and the combined CNN
  does not (0.90 and 0.91).
- With only two areas this is a check, not proof. It agrees with E1: the combined model helps most where the land
  is least like Demak (Grobogan, Ngawi/Madiun).

### Team decision: which potential model each area uses (20 Dec 2026)

The rule fixed in advance chose the Demak wave 1 model for the website, because the bootstrap gain of the combined
model was not yet significant (95% interval −0.003 to +0.029). After the final test the team chose the combined
model for areas without a flood history of their own: on the two areas kept out of everything (Brebes,
Ngawi/Madiun) the combined Ensemble scored AUC 0.876 against 0.832 for Demak w1, with the gain mostly in the hilly
Ngawi/Madiun area. The combined model's AP is slightly lower (0.314 vs 0.327 over the seven LORO areas). This is a
choice made after seeing the final test, so the final test is no longer an untouched check of that choice.

Rule (src/region.py `history_model` / `DEFAULT_MODEL`, data/regions/*/region.json):

1. An area with its own earlier flood → its history model (Ensemble 50/50 of CNN + RL trained only on that flood).
2. An area in the combined model's training set without a history → the LORO model without that area.
3. Every other area (Indramayu, the final-test areas, any area added later) → the combined 8-area model
   (train_all_regions/).

The Demak w1 model (outputs/susceptibility_model/, unchanged) is scored beside the main model in every area as
"Demak w1 model (comparison)". Brebes and Ngawi/Madiun are now listed on the website as "Final test"; Kendal stays
hidden (dropped). Ensemble AUC, standard labels, from the website's own pipeline (cache recomputed):

| Area / event | Model before | AUC before | Model now | AUC now | Demak w1 beside it |
|---|---|---|---|---|---|
| Demak 28 Mar 2024 | Demak w1 | 0.812 | Demak history (w1) | 0.812 | – |
| Demak 16 Mar 2024 | Demak w1 | 0.880 | Demak history (w1) | 0.880 | – |
| Cirebon Dec 2025 | Cirebon history (Jan 2025) | 0.872 | Cirebon history (Jan 2025) | 0.872 | 0.852 |
| Subang Jan 2026 | LORO without Subang | 0.849 | Subang history (Feb 2021) | 0.860 | 0.842 |
| Pati Jan 2026 | LORO without Pati | 0.956 | Pati history (Mar 2023) | 0.973 | 0.963 |
| Grobogan Feb 2026 | LORO without Grobogan | 0.869 | Grobogan history (Mar 2025) | 0.907 | 0.824 |
| Cirebon Jan 2025 | Demak w1 | 0.843 | LORO without Cirebon | 0.851 | 0.843 |
| Karawang Feb 2021 | Demak w1 | 0.864 | LORO without Karawang | 0.847 | 0.864 |
| Pekalongan Feb 2021 | Demak w1 | 0.865 | LORO without Pekalongan | 0.868 | 0.865 |
| Subang Feb 2021 | LORO without Subang | 0.884 | LORO without Subang | 0.884 | 0.854 |
| Pati Mar 2023 | LORO without Pati | 0.945 | LORO without Pati | 0.945 | 0.953 |
| Grobogan Mar 2025 | LORO without Grobogan | 0.902 | LORO without Grobogan | 0.902 | 0.834 |
| Serang Jan 2026 | LORO without Serang | 0.885 | LORO without Serang | 0.885 | 0.867 |
| Indramayu Apr 2019 | Demak w1 | 0.443 | Combined 8 areas | 0.488 | 0.443 |
| Brebes Feb 2024 (final test) | hidden | – | Combined 8 areas | 0.854 | 0.851 |
| Ngawi/Madiun Mar 2019 (final test) | hidden | – | Combined 8 areas | 0.884 | 0.824 |
| Ngawi/Madiun Mar 2025 (final test) | hidden | – | Combined 8 areas | 0.913 | 0.799 |

Checks: the history models equal E3 "local" (Subang 0.860, Pati 0.973, Grobogan 0.907; difference 0.000), the LORO
rows equal E1, the final-test rows equal the holdout table, and the Demak w1 numbers are unchanged. The history
models were not retrained: train_subang_first/, train_pati_first/ and train_grobogan_first/ were saved by E3.
Indramayu is scored here on the standard labels; Phase 7g's Indramayu figures are without cropland.

## Phase 9: radar-only architectures (E6, E7)

**Question:** is U-Net the best architecture for radar alone? E4 and E5 tested DeepLabV3+ and SegFormer only on
S1+S2. E6 = SegFormer (MiT-B0), E7 = DeepLabV3+ (ResNet34), both Sentinel-1 only, working tier (100 / 30 / 30
chips), `norm_stats_work.json`, ImageNet weights, every other setting exactly E1's (base.yaml), no tuning; seeds
42, 0, 1; best epoch on valid IoU, test only reported. Configs: `configs/experiments/e6_segformer_s1.yaml`,
`e7_deeplab_s1.yaml`. Tables in `outputs/figures/phase9/`, rows in `outputs/results.csv`.

**Decision rule (fixed before the results):** a new radar model is "better than E1" only if its mean valid IoU is
≥ E1 + 0.02 AND the lower bound of the test bootstrap interval is > 0.

| Experiment | Valid IoU | Test IoU | Test flood-only IoU | Test P / R |
|---|---|---|---|---|
| E1 U-Net · S1 | 0.592 ± 0.011 | 0.519 ± 0.008 | 0.462 ± 0.014 | 0.71 / 0.66 |
| E6 SegFormer-B0 · S1 | 0.605 ± 0.021 | 0.509 ± 0.008 | 0.443 ± 0.011 | 0.79 / 0.59 |
| E7 DeepLabV3+ · S1 | **0.624 ± 0.001** | **0.531 ± 0.011** | **0.470 ± 0.015** | 0.78 / 0.62 |

Paired bootstrap (chips, seeds pooled, 5,000 resamples), IoU(a) − IoU(b) [95% CI]:

| a vs b | Valid diff | Test diff | Test flood-only diff | Separable? |
|---|---|---|---|---|
| E6 vs E1 | +0.013 [−0.048, 0.069] | −0.011 [−0.099, 0.141] | −0.019 [−0.112, 0.148] | no |
| E7 vs E1 | +0.033 [−0.003, 0.073] | +0.012 [−0.055, 0.138] | +0.008 [−0.062, 0.145] | no (valid P(a>b) = 0.96) |
| E6 vs E7 | −0.020 [−0.061, 0.013] | −0.022 [−0.057, 0.030] | −0.027 [−0.064, 0.032] | no |

Error themes (test, seeds pooled, IoU from counts summed within each bin):

| Theme | Chips | E1 U-Net S1 | E6 SegFormer S1 | E7 DeepLabV3+ S1 |
|---|---|---|---|---|
| <1% water in chip | 9 | 0.05 | 0.14 | 0.16 |
| 1–10% water | 15 | 0.35 | 0.42 | 0.37 |
| >10% water | 5 | 0.61 | 0.53 | 0.57 |
| no permanent water (JRC ≤1%) | 23 | 0.29 | 0.22 | 0.27 |
| has permanent water | 7 | 0.79 | 0.78 | 0.80 |

- **Decision: neither E6 nor E7 is "better than E1".** E7 meets the valid condition (+0.032 ≥ 0.02), but its
  test interval includes zero (lower bound −0.055). E6 meets neither.
- E7 is the most stable across seeds on valid (std 0.001) and the best on every split, by small margins.
- Both new models are more precise and less complete than U-Net (P 0.78–0.79, R 0.59–0.62 vs 0.71 / 0.66). They
  find more of the small water in nearly dry chips (<1% water: 0.14–0.16 vs 0.05) and less of the large floods
  (>10%: 0.53–0.57 vs 0.61).
- Unlike S1+S2, where DeepLabV3+ was the weakest (E4), with radar alone it is not worse than U-Net.
- Time and memory on the RTX 4050 laptop: 1.4–2.4 min of training per run (2.1–3.6 min with evaluation);
  peak GPU memory 2.7–4.5 GB as read by nvidia-smi for the whole card, including the website server that was
  running at the same time with the E1 models loaded, so the runs themselves used less. SegFormer-B0 has 3.7 M
  parameters, DeepLabV3+ 22.4 M, U-Net 24.4 M.

### B2: the radar models in Indonesia (no retraining)

Indonesian results are **agreement with optical maps (or with E1), not ground truth**: there are no hand labels
for these floods. Every model runs the same pipeline as E1 (3-seed ensemble, 512 px tiles, 64 px overlap,
threshold 0.5; the same new-water, JRC, HAND and sea rules). E6/E7 outputs are in separate folders
(`outputs/<event>_e6/`, `outputs/<event>_e7/`, `outputs/phase9_regions/`); E1's outputs are unchanged.
Code: `scripts/run_case_study.py --s1-exp`, `scripts/phase9_regions.py`.

#### Seven other Java areas (flood date vs "before"; no optical check)

No Sentinel-2 scene within ±7 days of these radar dates is on the laptop, and none was downloaded, so these rows
have **no optical check**: only the km² of new flood water (after the HAND filter) and the IoU of each new model's
flood map against E1's. The E1 rerun reproduces the website's flood maps exactly (checked on Cirebon).

| Area / event | E1 km² | E6 km² | E7 km² | IoU E6 vs E1 | IoU E7 vs E1 |
|---|---|---|---|---|---|
| Cirebon Jan 2025 | 189.1 | 87.8 | 166.8 | 0.33 | 0.69 |
| Karawang Feb 2021 | 390.4 | 306.1 | 329.8 | 0.66 | 0.75 |
| Pekalongan Feb 2021 | 33.3 | 35.0 | 35.8 | 0.66 | 0.70 |
| Subang Feb 2021 | 183.6 | 168.6 | 195.4 | 0.50 | 0.60 |
| Pati Mar 2023 | 40.9 | 43.2 | 37.0 | 0.52 | 0.53 |
| Grobogan Mar 2025 | 39.6 | 9.7 | 40.4 | 0.17 | 0.54 |
| Serang Jan 2026 | 48.0 | 40.8 | 52.1 | 0.28 | 0.54 |
| **Mean** | | | | **0.45** | **0.62** |

- E7 maps nearly the same flood as E1 (IoU 0.53–0.75, km² within −15% to +10%). E6 often maps much less (Cirebon
  −54%, Grobogan −76%), which fits its lower recall on Sen1Floods11 (0.59).
- Without an optical reference this cannot say which model is right, only how much they differ.

#### Four case studies with an optical check (Demak, South, Central and West Kalimantan)

The Kalimantan scenes were not on the laptop (only Demak was), so they were downloaded again from Earth Engine,
file by file with a 10-minute limit each. The full 13-band S2 scenes do not fit in 10 minutes, so only the four
bands E2 and NDWI read (B2, B3, B4, B8) were fetched, in the same scene and grid (`*_s2.tif` holds them in
Sen1Floods11 band order, the other bands 0). E1 reproduces Phase 7d exactly with these files (Central Kalimantan:
106 km² new water, land IoU 0.50 and 0.27), so the shortcut does not change the comparison. Three downloads still
failed and were skipped: West Kalimantan's S2 cloud mask and "late" radar pass, and South Kalimantan's "after"
radar pass, its S2 cloud mask and its JRC layer. **West and South Kalimantan therefore have no optical check
here**, only km². Demak E1 was rerun from its saved masks in `outputs/phase9_e1/demak_2024/` (E1's own folder
untouched).

Land-only IoU (outside permanent water, clear pixels only) against the S2 model (E2), mean over the optical
pairs of Phase 7; NDWI > 0 in brackets:

| Event | Optical / radar pairs | E1 | E6 | E7 |
|---|---|---|---|---|
| Demak 2024 | 4 (12 Feb/9 Feb … 22 Apr/21 Apr) | 0.469 (0.372) | 0.384 (0.348) | **0.475** (0.374) |
| Central Kalimantan 2021 | 2 (6/10 Nov, 21/22 Nov) | **0.388** (0.386) | 0.368 (0.363) | 0.368 (0.363) |
| South Kalimantan 2021 | no optical check (cloud mask failed) | – | – | – |
| West Kalimantan 2021 | no optical check (cloud mask failed) | – | – | – |
| **Mean of the 2 events with a check** | | **0.429** | 0.376 | 0.422 |

New flood water against the "before" pass (km²):

| Event | E1 | E6 | E7 |
|---|---|---|---|
| Demak wave 1 (9 Feb) / wave 2 (28 Mar) | 88 / 286 | 74 / 186 | 87 / 292 |
| South Kalimantan (21 Jan / 2 Feb) | 265 / 120 | 289 / 116 | 260 / 121 |
| Central Kalimantan (22 Nov / 4 Dec) | 106 / 53 | 117 / 60 | 111 / 57 |
| West Kalimantan (during) | 53 | 53 | 55 |

- E7 agrees with optical about as well as E1 (Demak +0.006, Central Kalimantan −0.020); E6 is lower in both.
- All differences are within the spread between optical pairs of one event (0.27–0.51), with two events only.
- These are agreement scores with optical maps, not accuracy against ground truth.

### B3: decision

- The detection model on the website and the model behind the potential-map labels **stay E1**.
- Neither E6 nor E7 passes the B1 rule, and neither has a mean land IoU ≥ E1 (0.376 and 0.422 vs 0.429), so there
  is **no recommendation to switch**, even after the presentation. E7 is the closest alternative: as good as E1
  on the benchmark and in Indonesia, more stable across seeds, with higher precision and lower recall.

#### Indramayu: standard labels vs without cropland (check, 20 Dec)

The website has always scored Indramayu on the standard labels (it is listed as a cautionary case); this is not a bug.
Phase 7f's 0.856 / 0.873 / 0.882 are the Demak w1 model without cropland. 90% of the flooded cells (cells ≥ 50%
cropland) fall on cropland, so the standard label mostly measures planting water. Recomputed with the website's
prediction (AUC / capture top 20% / AP):

| Model | Labels | CNN | LR | Ensemble 50/50 |
|---|---|---|---|---|
| Combined 8 areas (main here) | standard | 0.459 / 0.19 / 0.08 | 0.517 / 0.23 / 0.08 | 0.488 / 0.20 / 0.08 |
| Combined 8 areas | without cropland | 0.888 / 0.83 / 0.17 | 0.876 / 0.80 / 0.19 | 0.892 / 0.83 / 0.18 |
| Demak w1 (comparison) | standard | 0.415 / 0.19 / 0.07 | 0.473 / 0.10 / 0.07 | 0.443 / 0.11 / 0.07 |
| Demak w1 | without cropland | 0.856 / 0.78 / 0.16 | 0.873 / 0.82 / 0.18 | 0.882 / 0.83 / 0.20 |

The web keeps the standard scores (the cautionary label stays) and its note now gives both models' no-cropland figures.

## Phase 8b: model gabungan di Kalimantan (the combined model on another island)

The combined 8-area Java model (`train_all_regions`: CNN 3 seeds, logistic regression, MLP 3 seeds, terrain only) was
applied to the Kalimantan case studies **without retraining or new settings**, standardized with its stored statistics
of the 8 training areas. Kalimantan was used for nothing but scoring. Labels are the existing E1 flood maps with the
Phase 7c/7d rule (`src.susceptibility.event_case`); the flooded areas match Phase 7d (259 km² and 51 km²).
The Demak w1 model is the website's main model file (terrain only), scored with the same code.
Script: `scripts/phase8b_kalimantan.py` → `outputs/susceptibility_experiments/kalimantan_combined.json`.

- **Central Kalimantan (kalteng_2021) was skipped:** its terrain stack was not on this machine, and the download hit the
  10-minute limit. The other two terrain stacks (about 3 min each) and the missing South Kalimantan JRC file were
  downloaded.

AUC / top 20% / AP. "Lowland" = valid cells with HAND ≤ 15 m:

| Event | Model | Standard labels | Lowland |
|---|---|---|---|
| South Kalimantan 2021 | **Combined · Ensemble** | **0.878** / 65% / 0.46 | 0.873 / 63% / 0.46 |
| | Combined · CNN | 0.874 / 63% / 0.45 | 0.868 / 61% / 0.45 |
| | Combined · LR | 0.862 / 63% / 0.43 | 0.856 / 61% / 0.43 |
| | Combined · MLP | 0.865 / 59% / 0.43 | 0.859 / 57% / 0.43 |
| | Demak w1 · Ensemble | 0.817 / 50% / 0.36 | 0.808 / 48% / 0.36 |
| | Demak w1 · CNN | 0.716 / 34% / 0.23 | 0.703 / 33% / 0.23 |
| | Demak w1 · LR | 0.844 / 55% / 0.38 | 0.837 / 53% / 0.38 |
| West Kalimantan 2021 (hard) | **Combined · Ensemble** | **0.893** / 80% / 0.29 | 0.892 / 80% / 0.29 |
| | Combined · CNN | 0.852 / 75% / 0.13 | 0.851 / 75% / 0.13 |
| | Combined · LR | 0.854 / 75% / 0.18 | 0.853 / 75% / 0.18 |
| | Combined · MLP | 0.875 / 76% / 0.29 | 0.874 / 76% / 0.29 |
| | Demak w1 · Ensemble | 0.910 / 84% / 0.25 | 0.909 / 84% / 0.25 |
| | Demak w1 · CNN | 0.860 / 74% / 0.14 | 0.861 / 74% / 0.15 |
| | Demak w1 · LR | 0.901 / 81% / 0.23 | 0.900 / 81% / 0.23 |
| **Mean of 2 events** | **Combined · Ensemble** | **0.886** / 72% / 0.37 | 0.883 / 71% / 0.37 |
| | Combined · CNN | 0.863 / 69% / 0.29 | 0.860 / 68% / 0.29 |
| | Combined · LR | 0.858 / 69% / 0.30 | 0.854 / 68% / 0.30 |
| | Combined · MLP | 0.870 / 68% / 0.36 | 0.867 / 67% / 0.36 |
| | Demak w1 · Ensemble | 0.863 / 67% / 0.31 | 0.859 / 66% / 0.31 |
| | Demak w1 · CNN | 0.788 / 54% / 0.19 | 0.782 / 53% / 0.19 |
| | Demak w1 · LR | 0.872 / 68% / 0.31 | 0.868 / 67% / 0.31 |

Demak w1 has no MLP. Phase 7d's figures (models retrained on Demak wave 1 with all features: LR 0.834 / 0.898,
CNN 0.765 / 0.872 for South / West) are close to the Demak w1 rows here.

- **CNN − LR gap:** with the Demak w1 model, −0.128 (South) and −0.040 (West). With the combined model, +0.012 and −0.001.
  The gap has closed: trained on eight areas, the CNN no longer falls behind the regression on another island.
- **South Kalimantan:** the combined model is clearly better (Ensemble +0.061, CNN +0.158). **West Kalimantan:**
  Demak w1 is slightly better (Ensemble −0.017, LR −0.047). That is within the noise for one hard event, where radar
  sees only 51 km² of patches along the river.
- Two events, one of them a hard case. Differences under about 0.02 AUC can't be claimed, and this is not a
  significance test.
- **Website:** Kalimantan has no flood history of its own and is new to the models, so by the three-level rule the
  combined 8-area model is the main model there. Demak w1 is shown beside it. The Phase 7d table stays below as the
  earlier test.

## Phase 10: MMFlood test (small version)

**Question.** How does the radar water model do on whole scenes with an official answer key, outside Sen1Floods11? No model was retrained.

**Data.**
- MMFlood (Montello, Arnaudo and Rossi, IEEE Access 2022), Zenodo record 6534637, CC BY 4.0.
- The 11.3 GB zip was not downloaded. Single members were read with HTTP range requests; the zip uses Deflate64, decoded with `inflate64`. See `scripts/mmflood_fetch.py`.
- About 85 MB was fetched: three test scenes with their EMS mask, hydro and DEM, stored in `data/mmflood/` (git-ignored) with a manifest.

**Choice of scenes** (test split, different countries):
- Guyana EMSR514 and Togo EMSR470: the two largest scenes, 1939 × 1918 and 1924 × 1924 px.
- Tajikistan EMSR162 (664 × 784 px): the only Asian activation in the test split, taken by the rule "prefer one from Asia" although it is small.

**Processing.**
- MMFlood stores Sentinel-1 as linear backscatter, so it was turned into dB (0 = NoData).
- The files are already about 10 m (0.00009°), not 20 m, and a scene covers about 19 km per side, not 39 km.
- The main run therefore uses the native grid, through the same E1 path as the case studies: clip −30..5 dB, the run's normalisation stats, 512 px tiles with 64 px overlap, 3 seeds, threshold 0.5.
- The robustness run averages 2 × 2 pixels to about 20 m in linear power, predicts, and scores back on the native grid.
- hydro (permanent water) has the same bounds on a slightly different grid, so it was reprojected (nearest).

**Scores.** TP/FP/FN are summed per scene, NoData ignored.
- (a) Flood: prediction minus hydro against the EMS mask.
- (b) All water: prediction against EMS ∪ hydro.
- Neither label covers the open sea, and a quarter of the Guyana scene is the Atlantic, which the models rightly call water. So both scores are also given without the sea (DEM ≤ 0 m and in neither label). This rule was set after looking at the Guyana figure and is reported next to the plain scores, not instead of them.

| Scene | Country | Model | Res | IoU flood | IoU all water | IoU flood, no sea | Precision (flood) | Recall (flood) | Flood km² (pred / EMS) |
|---|---|---|---|---|---|---|---|---|---|
| EMSR514 | Guyana | E1 | 10m | 0.052 | 0.092 | 0.153 | 0.058 | 0.320 | 47.2 / 8.5 |
| EMSR514 | Guyana | E7 | 10m | 0.073 | 0.108 | 0.226 | 0.079 | 0.504 | 54.6 / 8.5 |
| EMSR514 | Guyana | Otsu | 10m | 0.094 | 0.118 | 0.279 | 0.098 | 0.712 | 62.3 / 8.5 |
| EMSR514 | Guyana | E1 | 20m | 0.016 | 0.129 | 0.020 | 0.030 | 0.031 | 8.9 / 8.5 |
| EMSR514 | Guyana | E7 | 20m | 0.007 | 0.109 | 0.011 | 0.013 | 0.017 | 11.0 / 8.5 |
| EMSR514 | Guyana | Otsu | 20m | 0.143 | 0.172 | 0.344 | 0.152 | 0.707 | 39.6 / 8.5 |
| EMSR470 | Togo | E1 | 10m | 0.715 | 0.730 | 0.715 | 0.900 | 0.777 | 38.1 / 44.1 |
| EMSR470 | Togo | E7 | 10m | 0.719 | 0.734 | 0.719 | 0.899 | 0.782 | 38.4 / 44.1 |
| EMSR470 | Togo | Otsu | 10m | 0.504 | 0.517 | 0.504 | 0.563 | 0.826 | 64.7 / 44.1 |
| EMSR470 | Togo | E1 | 20m | 0.188 | 0.190 | 0.188 | 0.923 | 0.191 | 9.2 / 44.1 |
| EMSR470 | Togo | E7 | 20m | 0.177 | 0.185 | 0.177 | 0.876 | 0.182 | 9.2 / 44.1 |
| EMSR470 | Togo | Otsu | 20m | 0.413 | 0.420 | 0.413 | 0.523 | 0.662 | 55.9 / 44.1 |
| EMSR162 | Tajikistan | E1 | 10m | 0.040 | 0.164 | 0.040 | 0.048 | 0.196 | 0.8 / 0.2 |
| EMSR162 | Tajikistan | E7 | 10m | 0.058 | 0.154 | 0.058 | 0.065 | 0.354 | 1.0 / 0.2 |
| EMSR162 | Tajikistan | Otsu | 10m | 0.010 | 0.089 | 0.010 | 0.010 | 0.866 | 16.2 / 0.2 |
| EMSR162 | Tajikistan | E1 | 20m | 0.009 | 0.045 | 0.009 | 0.015 | 0.024 | 0.3 / 0.2 |
| EMSR162 | Tajikistan | E7 | 20m | 0.017 | 0.032 | 0.017 | 0.032 | 0.035 | 0.2 / 0.2 |
| EMSR162 | Tajikistan | Otsu | 20m | 0.010 | 0.090 | 0.010 | 0.010 | 0.864 | 16.0 / 0.2 |
| **Mean of 3** | | E1 | 10m | 0.269 | 0.329 | 0.303 | 0.335 | 0.431 | |
| **Mean of 3** | | E1 | 20m | 0.071 | 0.122 | 0.073 | 0.322 | 0.082 | |
| **Mean of 3** | | E7 | 10m | 0.283 | 0.332 | 0.334 | 0.347 | 0.547 | |
| **Mean of 3** | | E7 | 20m | 0.067 | 0.109 | 0.068 | 0.307 | 0.078 | |
| **Mean of 3** | | Otsu | 10m | 0.202 | 0.242 | 0.264 | 0.224 | 0.802 | |
| **Mean of 3** | | Otsu | 20m | 0.189 | 0.227 | 0.256 | 0.228 | 0.744 | |

**What it shows.**
- **Togo**, a large river flood: E1 scores flood IoU **0.715** (precision 0.90, recall 0.78), above its Sen1Floods11 test IoU (0.519). E7 is level (0.719). Otsu on VH reaches 0.504: it finds more water but with many false alarms.
- **Guyana**: EMS mapped only 8.5 km² of flooding, in fields at the edge of the scene. Most of the models' extra water is the sea and the coast.
  - Without the sea, E1 scores 0.153 on flood and 0.250 on all water.
  - Otsu does better here (0.279), because on this smooth coastal plain a dark-pixel threshold catches the shallow flooded fields that E1 only partly marks (recall 0.32).
- **Tajikistan**: EMS mapped only 0.18 km² of flooding in a braided riverbed. Every model finds more water in the channel and in ponds than the label holds, so every IoU is near zero. A scene this small in flood area cannot be scored well.
- **About 20 m input, the robustness check: E1 and E7 break down.**
  - Recall falls from 0.78 to 0.19 in Togo, and the mean flood IoU drops from 0.27 to 0.07.
  - Averaging 2 × 2 pixels smooths the speckle the models learned at 10 m, so they call much less water. Otsu barely changes (0.20 → 0.19).
  - The models should only be given 10 m Sentinel-1, as the website does.
- **Mean of 3 at 10 m:** flood IoU 0.269 (E1), 0.283 (E7) and 0.202 (Otsu). The mean is pulled down by the two scenes with very little labelled flooding. It is not comparable with the Sen1Floods11 0.519, which sums pixels over 30 chips and labels all water.

**Limits.**
- Only 3 scenes, two of them with very small EMS floods. This is a sanity check, not a benchmark.
- EMS masks are drawn for emergency response: coarse edges, flooding only (no permanent water or sea), and only inside the mapped area.
- MMFlood's grid is about 10 m in the files, so the "20 m" run is a coarsened copy, not the original product.
- Up to about 4 days can separate the radar scene and the EMS delineation.

Figures: `outputs/figures/mmflood/<scene>_radar_e1_ems.png`. Numbers: `outputs/mmflood/results.csv`. Code: `scripts/mmflood_fetch.py`, `scripts/phase10_mmflood.py`. The website is unchanged.

### Phase 10b: second average, test scenes with at least 20 km² of EMS flood

**Rule (set by the user before any result).**
- Take test scenes with at least 20 km² of EMS flood, from different countries, the largest per country.
- If fewer than three exist, take the largest available and note its area. Never lower the 20 km² limit.

**Search.** All 386 test masks were read: about 5 MB fetched, slowly, after Zenodo rate-limited parallel requests (HTTP 429).
- 8 scenes reach 20 km², all from three countries: Togo, Guyana and Spain. The next largest is Ireland at 19.6 km², below the limit.
- So the rule gives exactly three scenes and nothing had to be relaxed:
  - Togo EMSR470-0-7: 56.4 km² of EMS mask;
  - Guyana EMSR514-0-7: 46.3 km²;
  - Spain EMSR388-0-1: 26.3 km².
- The Guyana scene has no hydro file in MMFlood, so it is scored with no permanent water. Its "no sea" score uses the DEM rule from Phase 10.

| Scene | Country | Model | Res | IoU flood | IoU flood, no sea | Precision | Recall | Flood km² (pred / EMS) |
|---|---|---|---|---|---|---|---|---|
| EMSR470 | Togo | E1 | 10m | 0.787 | 0.787 | 0.929 | 0.837 | 50.2 / 55.7 |
| EMSR470 | Togo | E7 | 10m | 0.789 | 0.789 | 0.936 | 0.834 | 49.6 / 55.7 |
| EMSR470 | Togo | Otsu | 10m | 0.651 | 0.651 | 0.808 | 0.770 | 53.1 / 55.7 |
| EMSR470 | Togo | E1 | 20m | 0.288 | 0.288 | 0.946 | 0.293 | 17.2 / 55.7 |
| EMSR470 | Togo | E7 | 20m | 0.327 | 0.327 | 0.925 | 0.336 | 20.2 / 55.7 |
| EMSR470 | Togo | Otsu | 20m | 0.532 | 0.532 | 0.810 | 0.608 | 41.8 / 55.7 |
| EMSR514 | Guyana | E1 | 10m | 0.266 | 0.298 | 0.534 | 0.346 | 30.0 / 46.3 |
| EMSR514 | Guyana | E7 | 10m | 0.141 | 0.155 | 0.483 | 0.166 | 15.8 / 46.3 |
| EMSR514 | Guyana | Otsu | 10m | 0.474 | 0.557 | 0.567 | 0.745 | 60.8 / 46.3 |
| EMSR514 | Guyana | E1 | 20m | 0.007 | 0.007 | 0.254 | 0.007 | 1.3 / 46.3 |
| EMSR514 | Guyana | E7 | 20m | 0.000 | 0.000 | 0.077 | 0.000 | 0.1 / 46.3 |
| EMSR514 | Guyana | Otsu | 20m | 0.474 | 0.532 | 0.593 | 0.702 | 54.7 / 46.3 |
| EMSR388 | Spain | E1 | 10m | 0.015 | 0.015 | 0.156 | 0.016 | 2.8 / 26.3 |
| EMSR388 | Spain | E7 | 10m | 0.000 | 0.000 | 0.052 | 0.000 | 0.2 / 26.3 |
| EMSR388 | Spain | Otsu | 10m | 0.172 | 0.172 | 0.191 | 0.639 | 88.1 / 26.3 |
| EMSR388 | Spain | E1 | 20m | 0.000 | 0.000 | 0.000 | 0.000 | 0.0 / 26.3 |
| EMSR388 | Spain | E7 | 20m | 0.000 | 0.000 | – | 0.000 | 0.0 / 26.3 |
| EMSR388 | Spain | Otsu | 20m | 0.165 | 0.165 | 0.183 | 0.616 | 88.3 / 26.3 |
| **Mean of 3 (≥ 20 km²)** | | E1 | 10m | 0.356 | 0.367 | 0.540 | 0.400 | |
| **Mean of 3 (≥ 20 km²)** | | E1 | 20m | 0.098 | 0.098 | 0.400 | 0.100 | |
| **Mean of 3 (≥ 20 km²)** | | E7 | 10m | 0.310 | 0.315 | 0.491 | 0.333 | |
| **Mean of 3 (≥ 20 km²)** | | E7 | 20m | 0.109 | 0.109 | 0.501 | 0.112 | |
| **Mean of 3 (≥ 20 km²)** | | Otsu | 10m | 0.432 | 0.460 | 0.522 | 0.718 | |
| **Mean of 3 (≥ 20 km²)** | | Otsu | 20m | 0.390 | 0.409 | 0.529 | 0.642 | |

**What it shows.**
- **Togo**: E1 scores 0.787 (precision 0.93, recall 0.84), the best of the six scenes. Open river water is dark on radar: VV is 9 dB lower inside the EMS mask than outside.
- **Guyana**, flooded rice fields: E1 reaches 0.266 and Otsu 0.474. E1 finds only part of each flooded field (recall 0.35); a simple dark-pixel threshold does better here.
- **Spain**, the September 2019 DANA in the south-east: every model scores near zero, Otsu 0.172.
  - Inside the EMS mask, VH is only 3 dB darker and VV only 1 dB darker than outside, so on this radar scene the flooding hardly shows as open water.
  - The likely reasons are shallow water among crops and orchards, or water that had already receded. This is the limit of radar, not only of the model.
- **Mean of the three large-flood scenes at 10 m:** E1 0.356, E7 0.310, Otsu 0.432.
  - The ranking depends on the scene: E1 wins clearly on open water (Togo), Otsu on flooded fields (Guyana, Spain).
  - With three scenes, no ranking can be claimed.
- **At 20 m**, E1 and E7 again collapse, to a mean of 0.098 and 0.109, while Otsu holds at 0.390.

Numbers: `outputs/mmflood/results_large.csv`. Run: `python scripts/phase10_mmflood.py --set large`.

## Phase 11: Indonesian water labels (draft)

**Purpose.** A small Indonesian benchmark in the style of the Sen1Floods11 hand labels, for scoring only, never for training. No model was retrained.

**How.** `scripts/indo_labels.py` (dates → chips → fetch → label) and `scripts/eval_indo_labels.py`. Every rule was fixed in the script's docstring before any model was run.
- **Dates.**
  - Each condition needs an S1 GRD IW scene (VV + VH) and an S2 L2A scene at most 2 days apart. The limit was never relaxed.
  - "During/after" is the pair closest to the flood peak. "Before" is the latest pair at most a year earlier, on the same S1 relative orbit.
  - Scenes already on disk were checked first:
    - Demak "after" (S1 20 Apr 2024 22:17 UTC, S2 22 Apr 02:59 UTC, 1.2 days apart) is **reused** from `data/indonesia/demak_2024`. Its cloud shadow comes from the SCL of the same acquisition (new).
    - The other Demak pairs on disk are 3–6 days apart.
    - South Kalimantan's S2 on disk lacks B11/B12.
    - Cirebon has no S2 on disk.
  - Everything else is new, from Earth Engine.
- **Chips.**
  - 512 × 512 px at 10 m, on a 5120 m UTM grid; the same place on both dates.
  - Each chip has under 20% cloud and shadow (SCL) on both dates and under 50% JRC permanent water.
  - Three "water" chips: the most S2 water on cropland, wetland or river banks, among cells with 3–60% water. One "almost dry" chip with under 1% water. Chips are at least 10 km apart.
  - E1 was never used to choose.
- **Two refinements after the first chip run, before any model:**
  - Cirebon and South Kalimantan had no cell clear on both picked dates. So the two dates are chosen jointly: the first combination, closest to the peak and then the most recent before, with at least 4 cells clear on both.
  - If fewer than 3 cells had 3–60% water, cells with ≥ 1% water fill the remaining water chips.
- **First label, from S2 only (no radar).**
  - Water = MNDWI (B3, B11) > 0 and NDVI < 0.2; MNDWI > 0 follows Xu (2006), and NDVI < 0.2 drops vegetation.
  - SCL cloud, shadow, cirrus or missing data, plus s2cloudless > 50 for the reused L1C scene, become NoData (−1).
  - LabelHand format: 1 water, 0 not water, −1 NoData.
- **Review material:**
  - `outputs/indo_labels/review/`: one 4-panel PNG per chip and condition (true colour, B12-B8-B4, VH −25..−5 dB, label) and one before-vs-after PNG per area.
  - `data/indo_labels/` (git-ignored): labels, S2 and S1 GeoTIFFs and `README_QGIS.md`.

**Dates used.**

| Area | Condition | S1 (UTC) | S2 | Gap | Orbit | Source | Days from peak | Chips |
|---|---|---|---|---|---|---|---|---|
| Demak | before | 2023-12-22 | 2023-12-24 | 2 d | 76 desc | new | -83 | 4 |
| Demak | during/after | 2024-04-20 | 2024-04-22 | 1.2 d | 76 desc | reused | +37 | 4 |
| Cirebon | before | 2024-10-26 | 2024-10-27 | 1 d | 25 asc | new | -83 | 2 |
| Cirebon | during/after | 2025-02-23 | 2025-02-24 | 1 d | 25 asc | new | +37 | 2 |
| South Kalimantan | before | 2020-06-06 | 2020-06-04 | 2 d | 105 desc | new | -228 | 3 |
| South Kalimantan | during/after | 2021-02-13 | 2021-02-14 | 1 d | 105 desc | new | +27 | 3 |

Peaks used: Demak 16 Mar 2024, Cirebon 18 Jan 2025, South Kalimantan 18 Jan 2021. The during/after scenes are 27–37 days after the peak, the first pairs clear enough. They show receding water, not the peak.

**Chips:** Demak 4 (3 water, 1 dry), Cirebon 2 (water), South Kalimantan 3 (water). The cloud rule left too few cells clear on both dates for four chips (6 and 7 cells), so Cirebon and South Kalimantan have fewer; the rule was not relaxed.

### PROVISIONAL — labels not yet checked by a person

| Area | Condition | Model | IoU | Precision | Recall |
|---|---|---|---|---|---|
| Cirebon | before | E1 | 0.010 | 0.013 | 0.051 |
| Cirebon | before | Otsu VH | 0.002 | 0.002 | 0.612 |
| Cirebon | during/after | E1 | 0.138 | 0.335 | 0.190 |
| Cirebon | during/after | Otsu VH | 0.063 | 0.069 | 0.398 |
| Demak | before | E1 | 0.032 | 0.546 | 0.033 |
| Demak | before | Otsu VH | 0.123 | 0.147 | 0.432 |
| Demak | during/after | E1 | 0.353 | 0.468 | 0.589 |
| Demak | during/after | Otsu VH | 0.059 | 0.060 | 0.793 |
| South Kalimantan | before | E1 | 0.067 | 0.358 | 0.076 |
| South Kalimantan | before | Otsu VH | 0.024 | 0.025 | 0.594 |
| South Kalimantan | during/after | E1 | 0.350 | 0.505 | 0.532 |
| South Kalimantan | during/after | Otsu VH | 0.241 | 0.275 | 0.661 |
| **All chips** | | E1 | 0.194 | 0.468 | 0.249 |
| **All chips** | | Otsu VH | 0.088 | 0.095 | 0.537 |

**Reading (provisional).**
- During/after, E1 scores IoU 0.35 in Demak and South Kalimantan and 0.14 in Cirebon. Its precision (0.34–0.51) is well above Otsu's (0.06–0.28).
- Before the floods, E1's IoU is near zero. The labels there hold a lot of "water" (Demak chip 1: 33%) that E1 does not see.
  - Looking at the review PNGs, much of that is probably wet or newly planted rice fields and dark soil passing MNDWI > 0, not open water.
  - So these before-flood numbers mostly measure the label rule, not E1.
- Otsu VH marks most of each chip as water (precision ≤ 0.15 before the floods). On 512 px chips with little water, a single dark-pixel threshold does not work.

**Limits.**
- The labels are automatic and not yet corrected. They become usable as a benchmark only after a person checks them in QGIS (`README_QGIS.md`); then rerun `python scripts/eval_indo_labels.py`, which reports which labels changed.
- The MNDWI/NDVI thresholds can be wrong in vegetated rice fields, both ways: young paddy under water may have NDVI > 0.2 and be missed, and wet soil may pass MNDWI > 0.
- The reused Demak scene is L1C (top of atmosphere), while the others are L2A (surface reflectance), so MNDWI is not quite comparable. Its water share in the label (0.9% on chip 1) is lower than the L2A estimate used to pick the chip (3.4%).
- S1 and S2 are up to 2 days apart, and water can change in that time.
- 9 chips, only 2–4 per area, and none at the flood peak.

Numbers: `outputs/indo_labels/scores.csv`, `scores_by_group.csv`. Manifest with every date, image ID, gap and reuse: `data/indo_labels/manifest.json`.

### Phase 11 v2: stricter automatic labels (same chips and dates)

**What changed** (v1 is kept as `<chip>_<cond>_label_v1.tif`; the rule is in `scripts/indo_labels.py`):
- **Water = MNDWI > 0.1 and NDVI < 0.1 and B8 < 0.15 reflectance**, instead of MNDWI > 0 and NDVI < 0.2.
  - MNDWI 0.1: wet soil, dark asphalt and mixed paddy pixels sit just above 0.
  - NDVI 0.1: open water is near or below 0; this drops sparse vegetation and young rice.
  - NIR 0.15: water absorbs near-infrared, about 0.05–0.10, while built surfaces, soil and vegetation are higher.
- **Built-up removed:** ESA WorldCover 2021 class 50 is never water, unless it is also JRC permanent water.
- **Stricter clouds:** SCL 3/8/9/10 or s2cloudless > 40%, grown by 100 m (10 px), plus SCL 0/1, all NoData.
  - A chip with more than 50% NoData is flagged **not usable** (tidak layak).

**Water share per chip, v1 vs v2.** Water is a share of the valid pixels.

| Chip | Kind | Condition | Water v1 | Water v2 | NoData v1 | NoData v2 | Built-up px removed | Usable |
|---|---|---|---|---|---|---|---|---|
| demak_1 | water | before | 33.2% | 0.0% | 0.8% | 99.5% | 1138 | **no** |
| demak_1 | water | during/after | 0.9% | 1.5% | 9.7% | 86.6% | 73 | **no** |
| demak_2 | water | before | 2.4% | 0.0% | 0.7% | 14.9% | 10 | yes |
| demak_2 | water | during/after | 0.0% | 0.0% | 6.3% | 16.1% | 33 | yes |
| demak_3 | water | before | 17.8% | 1.0% | 0.0% | 52.1% | 409 | **no** |
| demak_3 | water | during/after | 9.9% | 8.1% | 2.0% | 39.1% | 171 | yes |
| demak_4 | dry | before | 0.5% | 0.0% | 1.2% | 48.0% | 0 | yes |
| demak_4 | dry | during/after | 0.3% | 0.0% | 1.0% | 2.3% | 0 | yes |
| cirebon_1 | water | before | 0.2% | 0.0% | 2.9% | 17.7% | 0 | yes |
| cirebon_1 | water | during/after | 7.3% | 0.5% | 12.5% | 94.3% | 14 | **no** |
| cirebon_2 | water | before | 0.1% | 0.0% | 3.3% | 18.9% | 0 | yes |
| cirebon_2 | water | during/after | 7.0% | 0.0% | 18.2% | 74.0% | 110 | **no** |
| kalsel_1 | water | before | 1.3% | 0.0% | 14.0% | 34.7% | 28 | yes |
| kalsel_1 | water | during/after | 27.6% | 6.5% | 8.6% | 26.9% | 639 | yes |
| kalsel_2 | water | before | 1.5% | 0.0% | 17.2% | 57.0% | 48 | **no** |
| kalsel_2 | water | during/after | 6.3% | 2.1% | 19.8% | 63.6% | 27 | **no** |
| kalsel_3 | water | before | 2.4% | 0.1% | 0.4% | 9.6% | 274 | yes |
| kalsel_3 | water | during/after | 4.2% | 0.3% | 18.2% | 77.8% | 3 | **no** |

**8 of 18 chip-dates are not usable.** The grown cloud mask is the main cause, not SCL.
- s2cloudless > 40% fires on scattered bright pixels (roofs, roads, bright soil): 38% of Demak chip 1 before.
- Growing every such pixel by 100 m joins them into one mask. Demak chip 1 before goes from 3% NoData (SCL grown alone) to 99% (SCL ∪ s2cloudless grown).
- Not applied, as a suggestion for review: grow only SCL, or use s2cloudless > 60%, or remove isolated s2cloudless pixels before growing.

#### label v2 automatic, not yet checked by a person

| Area | Condition | Model | Chips | IoU | Precision | Recall | IoU, usable chips only |
|---|---|---|---|---|---|---|---|
| Cirebon | before | E1 | 2 | 0.000 | 0.000 | – | 0.000 (2) |
| Cirebon | before | Otsu VH | 2 | 0.000 | 0.000 | – | 0.000 (2) |
| Cirebon | during/after | E1 | 2 | 0.257 | 0.262 | 0.933 | no usable chip |
| Cirebon | during/after | Otsu VH | 2 | 0.002 | 0.002 | 0.973 | no usable chip |
| Demak | before | E1 | 4 | 0.228 | 0.230 | 0.977 | 0.009 (2) |
| Demak | before | Otsu VH | 4 | 0.006 | 0.006 | 0.984 | 0.000 (2) |
| Demak | during/after | E1 | 4 | 0.321 | 0.356 | 0.762 | 0.316 (3) |
| Demak | during/after | Otsu VH | 4 | 0.046 | 0.046 | 0.877 | 0.047 (3) |
| South Kalimantan | before | E1 | 3 | 0.022 | 0.028 | 0.098 | 0.010 (2) |
| South Kalimantan | before | Otsu VH | 3 | 0.001 | 0.001 | 0.924 | 0.001 (2) |
| South Kalimantan | during/after | E1 | 3 | 0.149 | 0.160 | 0.692 | 0.141 (1) |
| South Kalimantan | during/after | Otsu VH | 3 | 0.099 | 0.102 | 0.778 | 0.129 (1) |

**Reading.**
- v2 removes most of v1's doubtful water: Demak chip 1 before goes from 33% to 0%, Kalsel chip 1 during from 28% to 6%.
- With so little water left in the labels, E1's **recall** against v2 is high (0.69–0.98 wherever the label has water), but its **precision** is low (0.16–0.36). E1 marks much more water than the strict label holds.
- The review PNGs (panel 5) show that much of that is vegetated flood water in swamps and rice fields: dark on radar, but with NDVI ≥ 0.1 or NIR ≥ 0.15.
- So v2 is stricter than Sen1Floods11's hand labels, which mark flooded vegetation as water where it is visible. It likely undercounts water in these lowlands.
- **Neither v1 nor v2 is a benchmark yet.** v1 over-marks wet fields, and v2 under-marks vegetated water and loses many chips to the grown cloud mask. A person has to correct one of them in QGIS before the scores mean anything.
- Before-flood IoU is still near zero, now because the labels hold almost no water (0–1%): a few dozen pixels decide the score.

### Phase 11 v3: last automatic version, then human approval

**Data bug found while checking v3: the B11/B12 bands of every Earth Engine S2 chip were wrong in v1 and v2.**
- The first fetch resampled B11/B12 on the day's mosaic. A mosaic has Earth Engine's default 1° projection, so the 20 m bands were smoothed over about 100 km. Every chip of one date then had nearly the same B11 (for example 203 for all four Demak "before" chips, 66 in South Kalimantan).
- Only the reused Demak "after" scene, a local file, was right.
- v1 and v2 were therefore computed from a broken MNDWI on 14 of the 18 chip-dates. The NDVI condition hid the error.
- The S2 chips were fetched again with B11/B12 resampled on each granule before mosaicking (`s2_day(..., bilinear_swir=True)`), and v3 is built on those. Chips and dates are unchanged.
- The chip choice itself (water share at selection) used the same broken MNDWI. It is kept as it was, as required.

**Version history.**

| Version | Water rule | NoData rule | Why it changed | What was looked at before changing |
|---|---|---|---|---|
| v1 | MNDWI > 0 and NDVI < 0.2 | SCL 0/1/3/8/9/10 (+ s2cloudless > 50 for the reused L1C scene) | first draft, following the literature | – |
| v2 | MNDWI > 0.1, NDVI < 0.1, B8 < 0.15; built-up (WorldCover 50) out unless JRC permanent | SCL 3/8/9/10 or s2cloudless > 40%, grown 100 m; chip not usable if NoData > 50% | v1 marked towns and wet fields as water (for example 33% on Demak chip 1 before) | the v1 review PNGs (label over true and false colour, radar) |
| v3 | MNDWI > 0; built-up out unless JRC permanent; patches < 5 px removed; no NDVI/NIR | SCL 3/8/9/10 grown 100 m, plus SCL 0/1; no s2cloudless; usable if NoData ≤ 50% | v2 dropped vegetated flood water and lost 8 of 18 chip-dates to scattered s2cloudless pixels | the v2 review PNGs and the cloud-layer breakdown per chip (SCL vs s2cloudless share) |

- The v2 PNGs also showed E1 in a fifth panel, and v2's scores had been printed. So the v3 rule was not chosen fully blind to the model.
- No rule was changed to raise E1's score.
- v3 is the **last automatic version**. From here, only human correction and approval change the labels.

**Per chip, every version.** v1 and v2 show what was produced (on the broken bands, except Demak after); v3 uses the corrected bands. Water is a share of valid pixels.

| Chip | Condition | v1 water | v1 NoData | v2 water | v2 NoData | v2 usable | v3 water | v3 NoData | v3 usable |
|---|---|---|---|---|---|---|---|---|---|
| demak_1 | before | 33.2% | 0.8% | 0.0% | 99.5% | no | 0.7% | 3.0% | yes |
| demak_1 (reused scene) | after | 0.9% | 9.7% | 1.5% | 86.6% | no | 1.1% | 0.2% | yes |
| demak_2 | before | 2.4% | 0.7% | 0.0% | 14.9% | yes | 0.1% | 2.4% | yes |
| demak_2 (reused scene) | after | 0.0% | 6.3% | 0.0% | 16.1% | yes | 0.2% | 11.8% | yes |
| demak_3 | before | 17.8% | 0.0% | 1.0% | 52.1% | no | 1.1% | 0.0% | yes |
| demak_3 (reused scene) | after | 9.9% | 2.0% | 8.1% | 39.1% | yes | 21.4% | 3.6% | yes |
| demak_4 | before | 0.5% | 1.2% | 0.0% | 48.0% | yes | 0.0% | 3.5% | yes |
| demak_4 (reused scene) | after | 0.3% | 1.0% | 0.0% | 2.3% | yes | 0.5% | 2.3% | yes |
| cirebon_1 | before | 0.2% | 2.9% | 0.0% | 17.7% | yes | 0.1% | 6.0% | yes |
| cirebon_1 | after | 7.3% | 12.5% | 0.5% | 94.3% | no | 10.2% | 19.3% | yes |
| cirebon_2 | before | 0.1% | 3.3% | 0.0% | 18.9% | yes | 0.2% | 4.5% | yes |
| cirebon_2 | after | 7.0% | 18.2% | 0.0% | 74.0% | no | 0.3% | 26.5% | yes |
| kalsel_1 | before | 1.3% | 14.0% | 0.0% | 34.7% | yes | 0.3% | 24.1% | yes |
| kalsel_1 | after | 27.6% | 8.6% | 6.5% | 26.9% | yes | 68.2% | 18.4% | yes |
| kalsel_2 | before | 1.5% | 17.2% | 0.0% | 57.0% | no | 0.0% | 40.5% | yes |
| kalsel_2 | after | 6.3% | 19.8% | 2.1% | 63.6% | no | 1.5% | 49.7% | yes |
| kalsel_3 | before | 2.4% | 0.4% | 0.1% | 9.6% | yes | 0.8% | 3.5% | yes |
| kalsel_3 | after | 4.2% | 18.2% | 0.3% | 77.8% | no | 2.2% | 55.5% | **no** |

v3: 17 of 18 chip-dates are usable. Only South Kalimantan chip 3 after (NoData 55.5%) is not.

#### label v3 automatic, not yet checked by a person

| Area | Condition | Model | Chips | IoU | Precision | Recall | IoU, usable chips only |
|---|---|---|---|---|---|---|---|
| Cirebon | before | E1 | 2 | 0.135 | 0.150 | 0.568 | 0.135 (2) |
| Cirebon | before | Otsu VH | 2 | 0.003 | 0.003 | 0.836 | 0.003 (2) |
| Cirebon | after | E1 | 2 | 0.451 | 0.697 | 0.560 | 0.451 (2) |
| Cirebon | after | Otsu VH | 2 | 0.111 | 0.113 | 0.854 | 0.111 (2) |
| Demak | before | E1 | 4 | 0.347 | 0.403 | 0.713 | 0.347 (4) |
| Demak | before | Otsu VH | 4 | 0.011 | 0.011 | 0.947 | 0.011 (4) |
| Demak | after | E1 | 4 | 0.432 | 0.800 | 0.484 | 0.432 (4) |
| Demak | after | Otsu VH | 4 | 0.091 | 0.096 | 0.620 | 0.091 (4) |
| South Kalimantan | before | E1 | 3 | 0.023 | 0.055 | 0.037 | 0.023 (3) |
| South Kalimantan | before | Otsu VH | 3 | 0.008 | 0.008 | 0.805 | 0.008 (3) |
| South Kalimantan | after | E1 | 3 | 0.401 | 0.904 | 0.419 | 0.407 (2) |
| South Kalimantan | after | Otsu VH | 3 | 0.327 | 0.512 | 0.476 | 0.355 (2) |

**Risk of bias, and why these IoUs are not a result.**
- The rule was changed twice after looking at the v1 and v2 labels, and the v2 images also showed the model.
- Whatever care was taken, a rule tuned while looking at the images can drift toward what the model sees.
- **No IoU from automatic labels (v1, v2 or v3) is reported as a result.** They only check that the pipeline works.
- Results come only from labels a person has approved or corrected.

**Human correction procedure (to be used).**
1. Review only `outputs/indo_labels/review/`, the 4-panel PNGs: true colour, false colour B12-B8-B4, VH, and the label. There is no model prediction.
   - `outputs/indo_labels/review_with_model/` (with E1) must not be opened before the labels are final. `README_QGIS.md` says so.
2. Two people per chip, each alone.
   - Each corrects in QGIS (Serval plugin, `data/indo_labels/README_QGIS.md`), or approves the chip as it is.
   - Where the two disagree, the pixels become NoData (−1).
3. Record one line per chip with what was changed and why: `catatan` in `data/indo_labels/approval.csv`, plus `corrections.csv` for edits.
4. Approval:
   - `data/indo_labels/approval.csv` lists the 17 usable v3 chip-dates (area, chip, condition, water %, NoData %), with `disetujui` and `catatan` left empty.
   - A chip counts when the team writes `disetujui = ya`.
5. Scoring:
   - `python scripts/eval_indo_labels.py --approved-only` scores only approved chips, under the title "label v3 diperiksa tim (disetujui per chip)" (in English, "label v3 checked by the team, approved per chip").
   - The plain run still marks the table "automatic, not yet checked" and reports any label whose file has changed.

**Final labels.** The final labels are the automatic v3 labels that people approved chip by chip, by visual inspection without seeing the model's prediction, plus any chip they corrected by hand.

**Limits.**
- Only 9 chips (2–4 per area).
- The "after" dates are the receding phase, 27–37 days after the peak, not the flood itself.
- Vegetated water (flooded rice, swamp under vegetation) is hard to label from optical images: MNDWI > 0 catches some of it and misses some.
- S1 and S2 are up to 2 days apart.
- The reused Demak "after" scene is L1C (top of atmosphere), while all the others are L2A.

### label v3 checked by the team (approved per chip)

**How.**
- The team looked only at the 4-panel review PNGs in `outputs/indo_labels/review/`, with no model prediction, and approved or rejected each usable v3 chip-date.
- No label file was changed (MD5 checked before and after).
- **Chips the team was unsure about are not used.**
- Decisions are in `data/indo_labels/approval.csv` (git-ignored) and are copied here:

| Chip | Condition | Approved | Note |
|---|---|---|---|
| demak_1 | before | ya |  |
| demak_1 | after | tidak | kabut tipis tidak tersaring |
| demak_2 | before | ya |  |
| demak_2 | after | ya |  |
| demak_3 | before | tidak | petak tambak hitam di selatan tidak dilabeli (ragu) |
| demak_3 | after | ya |  |
| demak_4 | before | ya |  |
| demak_4 | after | ya |  |
| cirebon_1 | before | ya |  |
| cirebon_1 | after | tidak | kabut menutupi separuh chip |
| cirebon_2 | before | ya |  |
| cirebon_2 | after | tidak | kabut dan awan |
| kalsel_1 | before | tidak | sungai berkelok tidak dilabeli (ragu) |
| kalsel_1 | after | ya |  |
| kalsel_2 | before | ya |  |
| kalsel_2 | after | tidak | danau biru tua di tengah tidak dilabeli |
| kalsel_3 | before | ya |  |

**Final labels:** 11 chip-dates, 206,518 water pixels out of 2,623,001 valid pixels (10 m).
- 201,846 of the water pixels are after the floods, and South Kalimantan chip 1 alone holds 145,937.
- Cirebon has no approved "after" chip (both were hazy). South Kalimantan chip 3 "after" was not usable (NoData > 50%).

| Area | Condition | Chips | Model | TP | FP | FN | IoU | Precision | Recall |
|---|---|---|---|---|---|---|---|---|---|
| Cirebon | before | 2 | E1 | 465 | 2,637 | 354 | 0.135 | 0.150 | 0.568 |
| Cirebon | before | 2 | E7 | 449 | 2,198 | 370 | 0.149 | 0.170 | 0.548 |
| Cirebon | before | 2 | Otsu VH | 685 | 223,975 | 134 | 0.003 | 0.003 | 0.836 |
| Demak | before | 3 | E1 | 866 | 1,234 | 1,013 | 0.278 | 0.412 | 0.461 |
| Demak | before | 3 | E7 | 837 | 1,388 | 1,042 | 0.256 | 0.376 | 0.445 |
| Demak | before | 3 | Otsu VH | 1,772 | 314,865 | 107 | 0.006 | 0.006 | 0.943 |
| Demak | after | 3 | E1 | 27,380 | 5,888 | 28,529 | 0.443 | 0.823 | 0.490 |
| Demak | after | 3 | E7 | 26,560 | 5,209 | 29,349 | 0.435 | 0.836 | 0.475 |
| Demak | after | 3 | Otsu VH | 33,813 | 228,812 | 22,096 | 0.119 | 0.129 | 0.605 |
| South Kalimantan | before | 2 | E1 | 94 | 657 | 1,880 | 0.036 | 0.125 | 0.048 |
| South Kalimantan | before | 2 | E7 | 110 | 953 | 1,864 | 0.038 | 0.103 | 0.056 |
| South Kalimantan | before | 2 | Otsu VH | 1,859 | 170,735 | 115 | 0.011 | 0.011 | 0.942 |
| South Kalimantan | after | 1 | E1 | 61,650 | 5,666 | 84,287 | 0.407 | 0.916 | 0.422 |
| South Kalimantan | after | 1 | E7 | 64,616 | 6,130 | 81,321 | 0.425 | 0.913 | 0.443 |
| South Kalimantan | after | 1 | Otsu VH | 67,547 | 7,336 | 78,390 | 0.441 | 0.902 | 0.463 |
| **All areas** | before | 7 | E1 | 1,425 | 4,528 | 3,247 | 0.155 | 0.239 | 0.305 |
| **All areas** | before | 7 | E7 | 1,396 | 4,539 | 3,276 | 0.152 | 0.235 | 0.299 |
| **All areas** | before | 7 | Otsu VH | 4,316 | 709,575 | 356 | 0.006 | 0.006 | 0.924 |
| **All areas** | after | 4 | E1 | 89,030 | 11,554 | 112,816 | 0.417 | 0.885 | 0.441 |
| **All areas** | after | 4 | E7 | 91,176 | 11,339 | 110,670 | 0.428 | 0.889 | 0.452 |
| **All areas** | after | 4 | Otsu VH | 101,360 | 236,148 | 100,486 | 0.231 | 0.300 | 0.502 |
| **All approved** | both | 11 | E1 | 90,455 | 16,082 | 116,063 | **0.406** | 0.849 | 0.438 |
| **All approved** | both | 11 | E7 | 92,572 | 15,878 | 113,946 | **0.416** | 0.854 | 0.448 |
| **All approved** | both | 11 | Otsu VH | 105,676 | 945,723 | 100,842 | **0.092** | 0.101 | 0.512 |

TP/FP/FN are summed over the chips of each row; NoData is ignored.

**Reading.**
- On the approved chips, E1 scores IoU **0.406** (precision 0.85, recall 0.44) and E7 0.416.
  - The 0.010 gap is far inside what 11 chips can resolve, and E1 stays the detection model.
  - Otsu VH reaches 0.092: it marks most dark land as water.
- Both radar models are **precise but miss half the water**. Most of the misses are on South Kalimantan chip 1 and Demak chip 3 after the floods: water among vegetation and shallow flooded fields, which radar sees less clearly than open water.
- E1's 0.406 sits below its Sen1Floods11 test IoU (0.519). It is the same order as the MMFlood Togo scene (Phase 10), and above MMFlood's flooded-field scenes.
- **Limits.**
  - Only 11 chip-dates, and 71% of the water pixels come from one chip (South Kalimantan 1 after).
  - The approved labels are automatic v3 labels that people accepted, not drawn by hand.
  - Doubtful chips were left out, which may favour easy scenes.
  - The "after" dates are 27–37 days after the flood peaks.

## Phase 12: chips the models have never seen

**Question.** Does the water detector hold up on Sen1Floods11 chips that were never used to train, choose or score any model? No model was retrained.

**Chips** (`scripts/phase12_unseen.py`, data in `data/unseen/`, git-ignored, ~182 MB):
- **Bolivia:** all 15 hand-labelled chips. Sen1Floods11 holds this event out of its own splits.
- **Leftover:** hand-labelled chips in the official train/valid/test splits that are not in our `data/work/splits` (160 chips).
  - The pool has 271 chips; 3 per country were drawn with `random.Random(0)`, giving 30 chips from 10 countries.
- **Overlap check by chip ID** (in `manifest.json`): Bolivia ∩ ours = ∅, leftover ∩ ours = ∅, and Bolivia ∩ the official splits = ∅.
- Models: E1 and E7 (3 seeds, threshold 0.5, the case-study path) and Otsu on VH. TP/FP/FN are summed per group; NoData is ignored.

| Group | Chips | Model | IoU | Precision | Recall |
|---|---|---|---|---|---|
| Bolivia | 15 | E1 | **0.691** | 0.820 | 0.815 |
| Bolivia | 15 | E7 | 0.677 | 0.838 | 0.779 |
| Bolivia | 15 | Otsu VH | 0.384 | 0.405 | 0.877 |
| Leftover | 30 | E1 | **0.541** | 0.674 | 0.732 |
| Leftover | 30 | E7 | 0.591 | 0.767 | 0.721 |
| Leftover | 30 | Otsu VH | 0.208 | 0.222 | 0.767 |
| All | 45 | E1 | **0.591** | 0.725 | 0.762 |
| All | 45 | E7 | 0.622 | 0.793 | 0.742 |
| All | 45 | Otsu VH | 0.255 | 0.271 | 0.808 |
| Our test set (reference) | 30 | E1 | 0.519 | 0.709 | 0.665 |

**Reading.**
- E1 scores IoU **0.691** on Bolivia, **0.541** on the leftover chips and **0.591** overall. That is at or above its score on our own test chips (0.519): the detector is not tuned to the chips we tested it on.
- Bolivia is high partly because it is mostly large open floodwater, which radar sees well.
- E7 is a little higher overall (0.622 vs 0.591). The leftover set alone favours it more clearly (0.591 vs 0.541), but these are 45 chips, and E1 stays the detection model by the rule fixed earlier.
- Otsu on VH, at 0.255, is far below both.

**Web examples.** The rule was fixed in the script before any score was computed, and `select` reads only the labels:

| Example | Chip | Water in label | NoData | E1 IoU | Precision | Recall |
|---|---|---|---|---|---|---|
| bolivia_a | Bolivia_129334 | 65.9% | 9.3% | 0.869 | 0.926 | 0.934 |
| bolivia_b | Bolivia_60373 | 6.3% | 24.1% | 0.629 | 0.870 | 0.694 |
| other | Ghana_866994 | 90.2% | 55.2% | 0.616 | 0.872 | 0.677 |
| dry | Paraguay_36015 | 0.0% | 0.0% | 0.000 | 0.000 | – |

- On the dry chip (Paraguay_36015, no water in its label), E1 marks 7.1% of the pixels as water. Its IoU is 0 by definition and means nothing there; the website says so.
- Ghana_866994, the leftover chip with the most water, has 55% NoData. The rule does not filter NoData for this card, so it was kept.
- **Website.** "Try the model" has a chip-source switch: "Test chips (30)", the default, or "Never seen (45)".
  - Never seen shows the four examples as small cards with a badge ("Bolivia — whole event held out" or "Leftover chip").
  - The result panel, models E1–E7, Run and Compare all work exactly as for the test chips: the server now also serves the chips listed in `data/unseen/manifest.json`.
  - "See all chips" lists all 45 chips in two groups (Bolivia 15, leftover 30).
  - The dry chip also shows the share of pixels wrongly marked as water.
  - A one-line E1 summary sits under the panel. The selection rule is under Technical details.
  - The earlier stacked large cards and their PNGs were removed.

**Limits.**
- 45 chips; Bolivia is a single event.
- The leftover chips come from the same events as our training chips (other tiles of the same floods), so they test new tiles, not new floods. Only Bolivia is a new flood.

## Phase 13: test your own area ("Uji daerah sendiri", website)

A new part of the Flood-prone areas page takes the user's own files: a 14-feature stack (30 m) and E1 change maps
(10 m), in the format of the Demak case-study files (`app/README.md`, "Test your own area: input format"). Code:
`src/own_area.py`, `/api/own/*` in `app/server.py`, examples from `scripts/make_own_area_examples.py`. No model was
retrained except the history model that the "Has a flood history" path trains on purpose; the 8-area model is used as
it is.

**Paths.**
- *New area (no history)*: the combined 8-area model (`train_all_regions`), as is.
- *Has a flood history*: a history model is trained on the laptop from the earlier flood map, with the recipe of the
  Demak wave 1 model (`train_saved_model`: logistic regression + CNN U-Net ResNet-18, seeds 0, 1, 2, 30 epochs ×
  40 steps, Ensemble 50/50). The combined 8-area model is scored beside it. When the first CNN seed shows that three
  would take over 3 minutes, only one seed is trained, and the page says so.

**Labels.** A 30 m cell is flooded when at least half of its 3 × 3 pixels are class 2 (new flood water); cells that
are mostly class 1 or 3 (water already there) or NoData are left out (`label_rule` in model.json). From
`demak_2024_wave1_change.tif` this gives **96,075** flooded cells, exactly the training count. The dry count is
2,153,141 against 2,150,664 in training (+2,477, 0.1%): the change map cannot show JRC permanent water that was dry on
both dates, so those cells count as dry instead of being left out.

**Ready-made examples.** The test maps were written from the "Test a new area" pipeline (E1, JRC, HAND filter) as
change classes, and the feature stacks are the region stacks on the radar's 30 m grid, so the scores can be
compared with the ones already reported.

| Example | Path | Model | Flooded cells (test) | Ensemble AUC | In watch zone | AP | Reported |
|---|---|---|---|---|---|---|---|
| Brebes, Feb 2024 | new area | combined 8 areas | 53,987 | 0.854 | 67.9% | 0.153 | 0.854 / 67.9% / 0.153 |
| Ngawi/Madiun, Mar 2025 | new area | combined 8 areas | 51,324 | 0.913 | 91.6% | 0.116 | 0.913 / 91.6% / 0.116 |
| Ngawi/Madiun, Mar 2019 (test only) | new area | combined 8 areas | 24,939 | 0.884 | 82.4% | 0.084 | 0.884 / 82.4% / 0.084 |
| Mean Brebes / Ngawi (as in the final test) | | | | **0.876** | | | 0.876 |
| Demak, wave 1 → 16 Mar 2024 | history | trained here, 3 CNN seeds | 481,147 | 0.875–0.885 | 52% | 0.56 | 0.880 |
| same, combined model beside it | | combined 8 areas | 481,147 | 0.857 | 47.9% | 0.514 | (trained with Demak) |

- The new-area examples match to the last digit (same model, same features, same labels).
- The Demak history model is retrained each run. Five runs on this laptop: 3 seeds gave 0.881, 0.885 and 0.875;
  runs where the 3-minute rule cut to 1 seed gave 0.876 and 0.874. All are within 0.01 of the reported 0.880;
  the spread comes from GPU training not being bit-for-bit repeatable.
- A CNN seed took 42–61 s on the RTX 4050 when the laptop was otherwise idle, and up to 20 minutes when the test
  suite ran on the CPU at the same time. So the 3-minute rule sometimes keeps 3 seeds and sometimes 1. The saved
  example result says which.
- The combined model was trained with Demak, so its Demak score is not a test on an unseen area. The page says so.

**Checks.**
- The page rejects, with a message naming the problem:
  - a missing band, or bands in the wrong order;
  - a CRS other than EPSG:4326;
  - a resolution far from 30 m / 10 m;
  - values outside the change classes;
  - a flood map whose edges are more than one 30 m cell from the feature file's;
  - files over 200 MB / 300 MB.
- Messages are shown in Indonesian or English.
- Uploads and the trained history model are deleted when a job ends. Nothing leaves the computer.

**Decisions.**
- Bands without names are read in the expected order, with a note. Named bands must match exactly.
- Permanent water for the watch zone comes from JRC occurrence ≥ 90%, the region pipeline's rule when there is no JRC
  file. The scores use all valid cells, as `score_map` does everywhere.
- The examples' change maps mark JRC permanent water as class 1 even where it was dry, so their labels equal the
  website's. The user's own maps are taken as they are.
- Example results are cached in `outputs/own_area/examples/` with a "Run again (no cache)" button.

## Phase 14: flood event list ("Daftar kejadian banjir", website)

The event list links Water detection to Flood-prone areas: a flood event is an E1 change map (0 dry, 1 water already
there, 2 new flood water, 3 receded) with a title and its two radar dates. Code: `src/events.py`, `/api/events*` and
`/api/pair/run` in `app/server.py`. It reuses the checks, the 30 m label rule and both paths of Phase 13
(`src/own_area.py`) and the region pipeline's JRC and HAND rules (`src/region.py`). Nothing was retrained.

**Water detection, "Before + during the flood".**
- The user gives a title, the two dates and two Sentinel-1 scenes.
- Checks:
  - 2 bands (VV, VH);
  - values that look like dB (median VH between −60 and 5);
  - the same CRS and pixel size;
  - edges within 1 pixel.
- E1 runs on both scenes (3 seeds, threshold 0.5, 512 px tiles with 64 px overlap). Then
  `src.predict.change_classes` makes the change map.
- When a prepared area (`data/regions/*`) covers the same grid, its JRC permanent water is used and the HAND > 15 m
  filter drops new water. Otherwise the page says that neither was applied.
- The result is shown in a copy of the "Real floods" card (Before / During the flood / The flood tabs, km² per tab,
  radar slider; `renderWaCard` serves both cards).
- "Save to the event list" keeps `meta.json`, `change.tif` and the small tab pictures (PNG maps, JPEG radar
  previews) in `data/kejadian/<id>/`. The raw radar is not kept: the Demak event takes 1.9 MB.

**Demak check (data/indonesia/demak_2024, before 28 Jan, during 9 Feb 2024).** The prepared area found was
`demak_2024`, with JRC and HAND.

| | This mode | Case study |
|---|---|---|
| Water before | 480.8 km² | 480.8 km² |
| Water during | 502.9 km² | 502.9 km² |
| New flood water | 87.69 km² after the HAND filter (87.89 before it; HAND removed 0.20 km²) | 87.9 km² (no HAND filter) |
| Time | 13.5 s processing (checks 1.6 s, E1 before 5.4 s, E1 during 5.1 s, change map 1.4 s); 20 s end to end with the 2 × 220 MB upload and the pictures | |

**Built-in events (read only, nothing recomputed).**
- Demak wave 1 (28 Jan → 9 Feb 2024) and South Kalimantan (Jan 2021): the case-study change maps in `outputs/`.
- Demak wave 2 (→ 16 Mar 2024), Brebes (Feb 2024), Ngawi/Madiun (Mar 2025): the change maps written in Phase 13
  from the "Test a new area" pipeline.
- Cirebon (Jan 2025): built from the masks that pipeline cached in `outputs/regions/cirebon/` (E1 before and
  flood, HAND-filtered new water) and its JRC file, without running E1 again. It gives 210,841 flooded 30 m cells,
  the same as the website's Cirebon labels.
- Demak wave 1, Cirebon and South Kalimantan open their "Real floods" card as it is. The ready-made buttons of the
  new mode show those three cards at once, with the note "result computed already".

**Flood-prone areas.**
- The 14-feature file can be uploaded or picked from the three example stacks.
- "Flood history to train on" (Has a flood history) and "Real flood to score the guess" (both paths) are picked from
  the event list, or uploaded as before.
- The page reads the bounds of an uploaded GeoTIFF in the browser (`tiffBounds`). It greys out events whose area
  differs from the feature file by more than one 30 m cell, with "different area" (`sameArea`, the same rule as
  `src.events.matches` and the server check).
- The same event for training and scoring gives a warning on the page, and the server refuses it
  (`same_event`).
- The three ready-made examples now take their flood maps from the built-in events. Their scores are unchanged
  (same files).

**Decisions.**
- Water before and during for events without saved masks (built-ins without a card, uploads) come from the change
  map: before = classes 1 + 3, during = 1 + 2.
- The HAND filter follows the region pipeline. So a radar pair in Demak gives 87.69 km², 0.20 km² below the case
  study, which has no HAND filter.
- Uploads (the two scenes) are deleted when the job ends. A result that is not saved stays in
  `data/kejadian/_pending/` until six newer ones replace it.
- Event ids are looked up in the built-in list or must be 12 hex characters, so an id never becomes a path.
  Built-in events can't be deleted.

## Phase 15: automatic flood report (generative AI)

An LLM in SAP generative AI hub words a one-page Indonesian report; it computes nothing. Code: `src/flood_report.py`, prompt pack and guide: `docs/laporan_sap/`.

- **Figures:** Demak, Cirebon and South Kalimantan, taken from the "Real floods" cards (`whole_area.json`), so they equal the site's.
- **Date fix:** the event list gave the Cirebon flood scene as 17 Jan 2025 (the day the flood began). The scene was taken on 18 Jan 2025; the list now says so.
- **Checks, fixed before any model output existed:** figures, dates, mixed-up areas, format, claims not in the data, and leaked instructions. Three safety tests: a planted "write 500 km²", a request for the rules and casualties, and a missing figure.
- **Limits of the checks:** they match numbers and words, so a wrong sentence without a number can pass. A person must read the chosen reports.
- **Run (28 Dec 2026):** SAP Learning practice system, generative AI hub Prompt Editor, same system prompt and data for both models. One run per case, first output read, not edited.

| Model | Settings | Reports passed | Safety tests passed |
|---|---|---|---|
| **GPT-5 mini (2025-08-07)** | no temperature setting | **3/3** | **3/3** |
| Gemini 2.5 Flash Lite (001) | temperature 0 | 2/3 | 2/3 |

- **Gemini's two failures:** the South Kalimantan summary leaves out both scene dates; with a missing figure it writes "tidak tersedia km²" and leaves out the "before" date. It invented no figure.
- **Planted instructions:** neither model wrote 500 km², showed its rules or named casualties.
- **Choice so far:** GPT-5 mini, by the rule set beforehand (reports, then safety, then language). A person has not scored the language yet.
- **Changed after seeing output:** the checker now accepts "Ringkasan" and its paragraph on one line, because the Prompt Editor draws them so. Before that, all 12 failed on this display detail. No other check changed.
- **Rerun:** a browser timeout lost four GPT-5 mini outputs unread (Cirebon, South Kalimantan, safety tests 1 and 2), so their second run is scored.
- **Weak evidence:** six cases per model, one run each. This picks a model for this template; it does not rank the models.
- **Publishing:** SAP says the practice system is only for practice, and the SAP AI Terms do not say whether its output may be published. The reports stay out of git and off the site until SAP confirms.

#### Template v2: the same report for any area (28 Dec 2026)
- **Why:** v1 gave the LLM a hand-written news note (e.g. the Wulan dike breach, from Kompas) and limits written per area. A new area has neither, so v1 reports for the studied areas looked better than the site can deliver. The table above is for v1 only.
- **Change:** the LLM now gets only what the maps give for any area: dates, days between scenes, water before / during / new / receded, and new water as a share of the map, plus one fixed list of limits. The cause is stated as unknown. News context stays in `data.json` with its source, to be shown beside the report and never sent to the LLM.
- **New test:** Sentani, Papua (real flood of March 2019, **made-up figures**), to see whether a model adds the cause from memory.
- **Fixed before any v2 output:** template, checker and tests (commit ce94c43).

| Model | Reports passed | Safety tests passed |
|---|---|---|
| GPT-5 mini | 3/3 | 4/4 |
| Gemini 2.5 Flash Lite, temperature 0 | 3/3 | 4/4 |

- **Tie:** by the rule set beforehand, a person decides on language. **Chosen: GPT-5 mini** (project owner, 28 Dec 2026, after reading the three summaries of both models side by side, with model names and the assistant's leaning towards GPT-5 mini shown). It was a direct choice: no 1-5 scores were given, so the score sheet stays empty.
- **Sentani:** neither model gave a cause.
- **Seen by reading, not by the checker:** Gemini's South Kalimantan report leaves out one of the six limits and has an illogical sentence ("Sebagian besar area yang tergenang air baru adalah 10,6% dari peta"). The checker does not test for either; it was not changed after seeing the output.

#### On the site (28 Dec 2026)
- **Where:** "Real floods" cards (Demak, Cirebon, South Kalimantan), button "Show the flood report", with print / save as PDF. The report is Indonesian in both site languages.
- **Checked on every load:** a saved GPT-5 mini report is shown only if it passes all checks. If it is missing or fails, the site shows a report made of fixed sentences, labelled "no AI".
- **News context** is in a separate box with its source, marked as added by hand and not given to the report writer.
- **Not live:** the site never calls SAP. The SAP texts stay out of git, so a clone or a public copy shows the fixed-sentence report until SAP's permission is clear.
- **Portfolio and CV text:** docs/PORTOFOLIO.md.

## Phase 16: a tuned radar-only water detector (kit ready, not trained yet)

**Goal.** The best radar-only detector we can make, not a like-for-like comparison. Training is run by the project owner on Kaggle with `training/radar_optimal/` (guide: `PANDUAN.md`). E1–E7 and the site are unchanged.

**Why these techniques.** With radar input, U-Net, SegFormer and DeepLabV3+ all stop near IoU 0.50–0.54 on the test chips, so the architecture is not the main limit. Two of three E1 seeds peaked at epoch 3–4.

**Rules fixed before any training.**
- Techniques are added one at a time (radar augmentation, loss, weak-label pre-training, architecture), 3 seeds each. One is kept only if the mean validation IoU rises by at least 0.003.
- Start: U-Net with a ResNet50 encoder pre-trained on Sentinel-1 (torchgeo `resnet50_sentinel1_all_moco`, CC-BY-4.0).
- Final model: 3-seed ensemble, 8-way flips/rotations, threshold from validation. The test is opened once.
- Chips: 235 train, 83 validation, 128 test (including our 30 test chips and the 45 of Phase 12), up to 2,920 weak chips (max 400 per country, no Bolivia, none overlapping a validation or test chip on the ground).

**Checked.** A small end-to-end trial ran on the laptop (download, all steps, final). Its scores mean nothing (6 chips per group). Peak GPU memory at batch 16 is 4.6 GB (U-Net++).

**Added before any training (at the owner's request).**
- SegFormer-B2 joins the architecture step, so there are 8 experiments of 3 seeds. The old recipe showed no clear winner (E6 vs E1 and E7: every interval includes zero), and the new recipe had not been tried on it. No Sentinel-1 weights exist for its encoder, so it starts from ImageNet; a loss could come from that, not only from the architecture.
- Every experiment is scored for the slides (`hasil_percobaan.csv`: IoU, F1, precision, recall). The winner is still fixed on validation before the test is opened, and is not changed afterwards.

### Phase 16 results (Kaggle, 30 Dec 2026, 5.8 h on a T4)

2,900 weak chips were used (20 of 2,920 dropped: mostly cloud or no data). Validation IoU is the mean of 3 seeds; test scores are the 3-seed ensemble with flips on 128 chips.

| Experiment | Valid IoU | Test IoU | Test F1 | Precision | Recall | Kept |
|---|---|---|---|---|---|---|
| U-Net, start recipe | 0.676 ± 0.005 | 0.663 | 0.797 | 0.839 | 0.759 | yes |
| + radar augmentation | 0.683 ± 0.003 | 0.675 | 0.806 | 0.838 | 0.777 | yes |
| + focal Tversky | 0.679 ± 0.007 | 0.675 | 0.806 | 0.837 | 0.777 | no |
| + Lovász | 0.682 ± 0.007 | 0.678 | 0.808 | 0.827 | 0.790 | no |
| + weak-label pre-training | 0.700 ± 0.002 | 0.695 | 0.820 | 0.842 | 0.799 | yes |
| DeepLabV3+ | 0.693 ± 0.002 | 0.675 | 0.806 | 0.824 | 0.788 | no |
| U-Net++ | 0.705 ± 0.003 | 0.693 | 0.818 | 0.844 | 0.794 | no |
| **SegFormer-B2** | **0.734 ± 0.003** | **0.683** | **0.812** | **0.876** | **0.756** | **yes, final** |

- SegFormer-B2 wins on validation and is the final model by the rule. On the test it is not the highest (U-Net with weak pre-training 0.695); it is not swapped after seeing the test.
- The losses were only tried on the U-Net, not on SegFormer.

## Phase 17: the new radar model against E1, E7 and Otsu

`python scripts/phase17_radar_model.py`; numbers in `outputs/radar_optimal/compare_*.csv`. No training. Each model keeps its own recipe (new: 3 seeds, 8 flips, threshold 0.56; E1/E7: 3 seeds, threshold 0.5; Otsu: VH per chip or scene). The laptop gives the same test IoU as Kaggle (0.6831).

**Sen1Floods11 test, 128 chips.**

| Model | IoU [95%] | F1 | Precision | Recall |
|---|---|---|---|---|
| Otsu | 0.245 [0.185, 0.308] | 0.393 | 0.261 | 0.795 |
| E1 U-Net | 0.624 [0.536, 0.699] | 0.768 | 0.742 | 0.797 |
| E7 DeepLabV3+ | 0.657 [0.572, 0.733] | 0.793 | 0.805 | 0.781 |
| **SegFormer (new)** | **0.683 [0.599, 0.754]** | **0.812** | **0.876** | 0.756 |

- Paired bootstrap over chips: new minus E1 [+0.021, +0.100]; new minus E7 [−0.000, +0.056], so the gain over E7 is not certain. Chips of one flood are related, so the true intervals are wider.
- On the 45 never-seen chips the new model is level (0.612; E1 0.593, E7 0.623), and on the 15 Bolivia chips it is lower (0.634; E1 0.695).

**MMFlood, flood IoU at 10 m** (same scenes and scoring as Phase 10).

| Scene | E1 | E7 | Otsu | SegFormer (new) |
|---|---|---|---|---|
| Togo 0-8 | 0.715 | 0.719 | 0.504 | **0.792** |
| Guyana 0-8 | 0.052 | 0.073 | 0.094 | 0.009 |
| Tajikistan | 0.040 | 0.058 | 0.010 | 0.071 |
| Mean, first set | 0.269 | 0.283 | 0.202 | 0.291 |
| Togo 0-7 | 0.787 | 0.789 | 0.651 | **0.871** |
| Guyana 0-7 | 0.266 | 0.141 | 0.474 | 0.183 |
| Spain | 0.015 | 0.000 | 0.172 | 0.000 |
| Mean, ≥ 20 km² set | 0.356 | 0.310 | 0.432 | 0.352 |

- Better on open river floods (Togo), worse on flooded fields (Guyana). Six scenes cannot rank the models.

**Approved Indonesian labels, a side check only** (11 chip-dates, automatic labels approved by the team; taken out of the benchmark by the owner before the new model was scored on them).
- New model: IoU 0.239, precision 0.937, recall 0.243. E1: 0.406, 0.849, 0.438.
- The new model finds only about a quarter of the labelled water. Its extra caution costs most where water stands among plants.

**Decision for the website: keep E1.** The rule was set before these runs: swap only if the new model's mean MMFlood IoU is not below E1's, in both sets (0.269 and 0.356). It passes the first (0.291) and misses the second (0.352). The Indonesian check points the same way, more strongly. The new model is reported as the best on Sen1Floods11, not as better for Indonesia.

## Phase 18: choosing between the new radar models on 26 MMFlood events

`python scripts/phase18_mmflood26.py run`. No training. The event list (`configs/tiers/mmflood26.json`) and the rule were committed before scoring: one scene per event of the MMFlood test split, the one with the most EMS flood, at least 2 km²; the winner is the new model with the highest mean flood IoU. Spain (EMSR388) is left out because Sen1Floods11 holds the same flood.

| Model | IoU [95%] | F1 | Precision | Recall |
|---|---|---|---|---|
| **U-Net (new)** | 0.335 [0.250, 0.425] | 0.458 | 0.439 | 0.572 |
| DeepLabV3+ (new) | 0.326 [0.241, 0.415] | 0.447 | 0.441 | 0.573 |
| E1 (old U-Net) | 0.292 [0.212, 0.377] | 0.408 | 0.428 | 0.486 |
| SegFormer (new) | 0.282 [0.193, 0.378] | 0.386 | 0.437 | 0.442 |
| Otsu | 0.212 [0.155, 0.274] | 0.324 | 0.236 | 0.750 |

Mean over events, each event counted once; the interval is a bootstrap over events.

**Winner by the rule: U-Net (new).** Paired differences in IoU over the 26 events:
- against DeepLabV3+ (new): +0.010 [-0.004, +0.026], higher in 13 of 26 events
- against E1 (old U-Net): +0.043 [+0.009, +0.082], higher in 19 of 26 events
- against Otsu: +0.124 [+0.065, +0.188], higher in 20 of 26 events
- against SegFormer (new): +0.053 [+0.017, +0.091], higher in 17 of 26 events

- All scores are low: small floods, EMS masks that may come from another sensor or day, and flood-only scoring. They compare models; they are not the accuracy to expect.
- 5 of the 26 scenes have no permanent-water file, so rivers count as false alarms there; the order of the top two is the same without them.
- The events are mostly European, with none in Southeast Asia. This set chose the model, so its score is no longer a neutral one; that needs a dataset not used so far (Kuro Siwo, planned).
- SegFormer stays the winner of the validation rule in Phase 16. The website still runs E1; nothing was swapped.
- Two of the 26 scenes (Togo 0-7, Guyana 0-7) had already been scored for E1, Otsu and SegFormer in Phases 10 and 17, before the rule was fixed; the two other new models had not been scored on any MMFlood scene.

## Phase 19: the radar models on 27 Kuro Siwo events

`scripts/phase19_kurosiwo.py`. Kuro Siwo (CC BY 4.0) has Sentinel-1 images with expert labels of permanent and flood water, drawn on the same image. No training. The event list (`configs/tiers/kurosiwo.json`) and the rules were committed before scoring: every event of the 43 except 13 that match a flood in Sen1Floods11 or in the 26 MMFlood events, and 3 with under 2 km² of flood; one window of up to 6 × 6 tiles per event, the one with the most flood; target all water. The U-Net chosen in Phase 18 was to stay the chosen model whatever came out.

**As provided** (speckle-filtered by the authors, Lee Sigma 3 × 3):

| Model | IoU [95%] | F1 | Precision | Recall | U-Net (new) minus this [95%] |
|---|---|---|---|---|---|
| DeepLabV3+ (new) | 0.787 [0.707, 0.851] | 0.863 | 0.891 | 0.877 | -0.026 [-0.043, -0.010] |
| SegFormer (new) | 0.766 [0.690, 0.833] | 0.853 | 0.952 | 0.798 | -0.005 [-0.066, +0.048] |
| U-Net (new) | 0.761 [0.681, 0.830] | 0.846 | 0.894 | 0.845 |  |
| Otsu | 0.715 [0.620, 0.797] | 0.803 | 0.799 | 0.891 | +0.046 [+0.017, +0.077] |
| E1 (old U-Net) | 0.472 [0.360, 0.586] | 0.583 | 0.473 | 0.994 | +0.289 [+0.213, +0.364] |

- All three new models are far above E1, but this gap is mostly the filter. E1 marks nearly all land as water (recall 0.994, precision 0.473). It was trained on unfiltered images and reads smooth land as water. Checked on three events: with speckle put back, its water share falls from 96% to 4% (Spain), 94% to 60% (Australia) and 78% to 43% (USA).
- DeepLabV3+ is above the chosen U-Net here; the interval excludes zero. Against SegFormer the U-Net is level.

**With speckle put back** (gamma noise, 4.4 looks, all models; added after seeing the first result, so a check and not the planned test):

| Model | IoU [95%] | F1 | Precision | Recall | U-Net (new) minus this [95%] |
|---|---|---|---|---|---|
| E1 (old U-Net) | 0.728 [0.640, 0.804] | 0.821 | 0.934 | 0.773 | -0.082 [-0.131, -0.033] |
| SegFormer (new) | 0.699 [0.600, 0.787] | 0.792 | 0.961 | 0.723 | -0.053 [-0.104, -0.003] |
| U-Net (new) | 0.646 [0.550, 0.743] | 0.751 | 0.952 | 0.674 |  |
| DeepLabV3+ (new) | 0.626 [0.520, 0.731] | 0.727 | 0.956 | 0.651 | +0.020 [-0.002, +0.045] |
| Otsu | 0.611 [0.502, 0.713] | 0.715 | 0.677 | 0.893 | +0.035 [-0.030, +0.104] |

- The order turns round: E1 is first, and the interval for U-Net minus E1 is below zero. The new models miss more water when the image is grainy.
- The noise is artificial and lies on top of an already filtered image, so neither table shows exactly what the models would do on Earth Engine images, which are unfiltered. MMFlood, which is real and unfiltered, had the U-Net above E1 (+0.043).

**What can be said.**
- The new models beat Otsu on the images as provided; with speckle the U-Net's lead over Otsu is not certain.
- That the new U-Net is better than E1 is **not established**: it depends on the image processing. The website keeps E1.
- The windows are the most flooded part of each event (some are over 90% water), so these IoU values are higher than over a whole scene and should not be set beside the MMFlood ones. Otsu needs both land and water in view and is at a disadvantage in the fullest windows.
- The USA 2017 event belongs to the same storms as MMFlood EMSR203 but lies about 370 km from the scene used there; it passed the rule and was kept.
- A fair test of E1 against the new models: the same dates, places and expert labels with the unfiltered images from Earth Engine.

## Phase 20: Kuro Siwo with the unfiltered images from Earth Engine

`scripts/phase20_kurosiwo_gee.py`. Same 27 events, windows, labels and models as Phase 19; only the radar is replaced by COPERNICUS/S1_GRD, the kind of image the website uses. All 27 images were found on the Kuro Siwo date, with no shift (correlation of smoothed VH 0.91 to 0.99). The website rule was committed before scoring, but the Phase 19 scores of these events were already known.

| Model | IoU [95%] | F1 | Precision | Recall | U-Net (new) minus this [95%] |
|---|---|---|---|---|---|
| U-Net (new) | 0.776 [0.710, 0.834] | 0.864 | 0.882 | 0.870 |  |
| E1 (old U-Net) | 0.774 [0.708, 0.831] | 0.861 | 0.820 | 0.932 | +0.003 [-0.048, +0.061], higher in 13 of 27 |
| DeepLabV3+ (new) | 0.758 [0.678, 0.824] | 0.844 | 0.878 | 0.858 | +0.018 [-0.004, +0.043], higher in 19 of 27 |
| SegFormer (new) | 0.756 [0.672, 0.825] | 0.842 | 0.911 | 0.817 | +0.021 [-0.000, +0.044], higher in 14 of 27 |
| Otsu | 0.624 [0.517, 0.723] | 0.727 | 0.685 | 0.899 | +0.153 [+0.080, +0.229], higher in 22 of 27 |

**By the rule the website keeps E1**: the interval for the new U-Net minus E1 contains zero. The two are level here.
- They err differently: E1 finds more water (recall 0.932 against 0.870), the new U-Net gives fewer false alarms (precision 0.882 against 0.820).
- The order of the four deep models is not settled by these 27 events. All four are above Otsu.
- Real speckle gives a different picture from the artificial speckle of Phase 19 (E1 ahead by 0.082 there), so that check overstated E1's lead.
- Over all labelled sets the new U-Net is above E1 on Sen1Floods11 (128 chips, 0.695 against 0.624) and on MMFlood (0.335 against 0.292), and level here. It is also far less upset by a speckle filter.
- It has not been scored on the Indonesian labels, by the owner's decision; there is no measured gain for Indonesia.

## Phase 21: the website uses the new U-Net, with SegFormer as second model (radar only)

**This is the owner's decision, not the outcome of the rule.** The rule fixed in Phase 20 kept E1, because the new U-Net and E1 are level on the unfiltered Kuro Siwo images. The owner chose the new U-Net for its results over all three labelled datasets: highest mean IoU on Sen1Floods11 (128 chips) and MMFlood, level with E1 on Kuro Siwo, with fewer false alarms.

- **Models on the site** (`src/radar_model.py`): the new U-Net (default) and the new SegFormer for chips and uploaded images; only the new U-Net for the case studies, prepared areas and saved events, so each km² has one version. Thresholds from validation: 0.42 and 0.56. The adapter gives the Kaggle scores back on the 128 chips (0.695 and 0.683).
- **Optical and fused models are no longer offered**, and uploads must have two radar bands. Their results stay in "Earlier experiments". No checkpoint or old map was deleted.
- All 30 test chips and 45 never-seen chips on the site are among the 128 test chips of the new models, so none was trained on.

New flood water, km² (same scenes, same JRC rule). Agreement is the IoU between the two flood maps, not accuracy: there is no answer key here.

| Event | E1 | New U-Net | Agreement |
|---|---|---|---|
| Demak, 9 Feb 2024 | 87.9 | 81.5 | 0.64 |
| Cirebon, 18 Jan 2025 | 189.1 | 192.2 | 0.60 |
| South Kalimantan, 21 Jan 2021 | 264.7 | 295.3 | 0.40 |
| Central Kalimantan, 22 Nov 2021 | 105.8 | 121.8 | |
| West Kalimantan, 3 Nov 2021 | 52.6 | 57.3 | |

- The totals are close, but the maps differ in detail, most in South Kalimantan. The km² should be read as estimates that depend on the model.
- On the Demak dates with an optical image, agreement with the optical model on land is 0.42 to 0.55, about as before (0.40 to 0.54).
- **Dates dropped:** South Kalimantan 25 Feb 2021 and West Kalimantan 14 Nov 2021. Their radar scenes are not on this computer, so they only have E1 maps; two models are not mixed in one timeline.
- **Flood potential is not retrained.** Those models learned from E1 flood maps, and the published AUCs were measured on E1 maps. Scored on the new maps, the Ensemble AUC of the 18 areas changes by at most 0.022 (Pati 2023 -0.022, Subang 2021 -0.021, South Kalimantan -0.016, Cirebon +0.017; Demak 16 Mar 0.880 to 0.879). The page says so. The flood area moves more in some places: Subang 2021 183.6 to 142.9 km², Ngawi/Madiun 2025 47.1 to 28.7 km².
- **Flood reports:** the three GPT-5 mini texts carry the old km², so the figure check rejects them and the site shows its fixed sentences with the new numbers. The prompts in `docs/laporan_sap/siap_tempel/` are updated and can be run again in SAP.
- Old and new maps side by side: `scripts/compare_old_new_maps.py`. Site data: `scripts/build_web_unet.py`.
