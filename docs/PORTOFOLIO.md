# Teks untuk portofolio dan CV

Semua angka di sini ada di [findings.md](findings.md). Ini proyek kelompok (COMP6826 Deep Learning, BINUS): sesuaikan
kata kerja di CV dengan bagian yang memang kamu kerjakan.

## Portofolio (Indonesia)

**FloodLens**
*Memetakan banjir dari satelit radar, menembus awan*

Saat banjir, awan sering menutupi citra satelit biasa. Proyek ini memakai radar Sentinel-1 yang menembus awan, lalu
melatih model deep learning untuk menandai air di citra itu. Webnya menampilkan peta sebelum dan saat banjir untuk
Demak, Cirebon, dan Kalimantan Selatan, serta laporan satu halaman untuk tiap kejadian.

- **Model:** U-Net, DeepLabV3+, dan SegFormer dibandingkan di dataset Sen1Floods11. U-Net radar mencapai IoU 0,52 di
  30 chip uji (rata-rata 3 seed) dan 0,59 di 45 chip lain yang tidak dipakai saat latihan.
- **Laporan dengan AI generatif:** prompt dirancang dan diuji di SAP generative AI hub pada dua model. AI hanya
  menyusun kalimat; semua angka berasal dari peta. Program memeriksa angka, tanggal, format, dan klaim penyebab, dan
  laporan yang tidak lolos tidak ditampilkan.
- **Uji keamanan prompt:** 4 kasus, termasuk instruksi sisipan dan data kosong. Model terpilih (GPT-5 mini) lulus 4 dari 4.
- **Batasan:** peta banjir di Indonesia adalah perkiraan dan belum dicek di lapangan. Laporan disusun lebih dulu lalu
  disimpan; web tidak memanggil SAP secara langsung.

**Teknologi:** Python, PyTorch, FastAPI, JavaScript, Google Earth Engine, SAP generative AI hub (Prompt Editor)

## Portfolio (English)

**FloodLens**
*Mapping floods from radar satellites, even through clouds*

Clouds often hide floods from ordinary satellite images. This project uses Sentinel-1 radar, which sees through
clouds, and trains deep-learning models to mark the water. The website shows before and during maps for Demak,
Cirebon and South Kalimantan, with a one-page report for each event.

- **Models:** compared U-Net, DeepLabV3+ and SegFormer on Sen1Floods11. The radar U-Net reaches an IoU of 0.52 on 30
  test chips (mean of 3 seeds) and 0.59 on 45 other chips not used in training.
- **Generative AI reports:** prompts designed and tested on two models in SAP generative AI hub. The AI only words the
  text; every figure comes from the maps. A program checks figures, dates, format and claims about the cause, and a
  report that fails is not shown.
- **Prompt safety tests:** 4 cases, including planted instructions and missing data. The chosen model (GPT-5 mini)
  passed 4 of 4.
- **Limits:** the Indonesian flood maps are estimates, not checked on the ground. Reports are written in advance and
  saved; the website does not call SAP live.

**Stack:** Python, PyTorch, FastAPI, JavaScript, Google Earth Engine, SAP generative AI hub (Prompt Editor)

## CV (Indonesia)

**FloodLens: Pemetaan Banjir dari Satelit Radar** · proyek kelompok, BINUS · 2026
- Melatih dan membandingkan model segmentasi (U-Net, DeepLabV3+, SegFormer) untuk mendeteksi air dari radar
  Sentinel-1; IoU 0,52 di data uji dan 0,59 di 45 chip tambahan yang tidak dipakai saat latihan.
- Merancang prompt laporan banjir di SAP generative AI hub, membandingkan 2 LLM, dan membuat pemeriksa otomatis untuk
  angka, tanggal, dan klaim tanpa dasar; model terpilih lulus 3/3 laporan dan 4/4 uji keamanan.
- Membangun web dua bahasa dengan FastAPI dan JavaScript untuk peta banjir, unggah citra, dan laporan siap cetak.

## CV (English)

**FloodLens: Flood Mapping from Radar Satellites** · team project, BINUS · 2026
- Trained and compared segmentation models (U-Net, DeepLabV3+, SegFormer) to detect water in Sentinel-1 radar; IoU
  0.52 on test data and 0.59 on 45 additional chips not used in training.
- Designed flood-report prompts in SAP generative AI hub, compared 2 LLMs, and built an automatic checker for figures,
  dates and unsupported claims; the chosen model passed 3/3 reports and 4/4 safety tests.
- Built a bilingual website with FastAPI and JavaScript for flood maps, image uploads and print-ready reports.

## Yang jangan ditulis

- "Terhubung langsung ke SAP" atau "integrasi SAP AI Core": promptnya dijalankan manual di Prompt Editor.
- "Akurasi 52%": IoU bukan akurasi.
- "Memprediksi kapan banjir terjadi": web hanya memetakan air dan daerah rawan.

## Sebelum web dibuka untuk umum

- Teks laporan dari SAP tidak ada di repo, karena izin menampilkannya ke publik belum jelas. Tanpa file itu, web
  menampilkan laporan kalimat baku tanpa AI, dengan label yang jelas.
- Peta, studi kasus, dan laporan kalimat baku cukup ringan. Unggah citra dan "Uji daerah baru" perlu server Python dan
  file model.
