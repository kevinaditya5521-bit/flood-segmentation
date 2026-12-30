# FloodLens: Flood Segmentation from Satellite Imagery

COMP6826 Deep Learning (BINUS) final project: pixel-level flood/water segmentation on Sen1Floods11 (Sentinel-1 SAR, Sentinel-2 optical, and fused inputs), comparing U-Net, DeepLabV3+ and SegFormer, with an Indonesian flood case study.

- Research plan: [ROADMAP.md](ROADMAP.md)
- Code plan, phase by phase: [CODE_ROADMAP.md](CODE_ROADMAP.md)

## Menjalankan web di laptop sendiri

Kode, tampilan web dan gambar petanya ada di repo ini. Model dan data terlalu besar untuk repo, jadi ada di
[GitHub Releases: model-web-v1](https://github.com/kevinaditya5521-bit/flood-segmentation/releases/tag/model-web-v1):

| File | Ukuran | Isi | Perlu? |
|---|---|---|---|
| `model_air_web.zip` | 640 MB | U-Net baru dan SegFormer baru, masing-masing 3 seed | wajib: semua deteksi air |
| `model_rawan_banjir.zip` | 270 MB | model gabungan 8 daerah dan model Demak | wajib: "Uji daerah sendiri" |
| `data_web.zip` | 770 MB | hasil daerah siap pakai, peta kejadian, file contoh | wajib: Daerah rawan banjir, tombol contoh |
| `model_pembanding.zip` | 570 MB | DeepLabV3+ baru dan U-Net awal (E1), pembanding di tabel hasil | tidak, web jalan tanpa ini |

Perlu Windows, Python 3.11, ruang kosong sekitar 15 GB, dan (opsional) GPU NVIDIA. Di PowerShell:

```powershell
git clone -b redesign-web https://github.com/kevinaditya5521-bit/flood-segmentation.git
cd flood-segmentation
py -3.11 -m venv .venv
.venv\Scripts\Activate.ps1
```

Pasang torch, pilih **satu**:

```powershell
# GPU NVIDIA
pip install torch==2.14.1 torchvision==0.29.1 --index-url https://download.pytorch.org/whl/cu126
```

```powershell
# tanpa GPU (tetap jalan, lebih lambat)
pip install torch==2.14.1 torchvision==0.29.1 --index-url https://download.pytorch.org/whl/cpu
```

```powershell
pip install -r requirements.txt
pip install -e .
```

Di folder `flood-segmentation`, unduh dan ekstrak ketiga zip yang wajib (zipnya boleh dihapus setelah itu):

```powershell
foreach ($f in "model_air_web", "model_rawan_banjir", "data_web") {
  curl.exe -L --fail -o "$f.zip" "https://github.com/kevinaditya5521-bit/flood-segmentation/releases/download/model-web-v1/$f.zip"
  tar -xf "$f.zip"
}
```

Unduh chip Sen1Floods11 dari sumber publiknya (sekitar 0,8 GB), lalu nyalakan web:

```powershell
python scripts/fetch_subset.py --out data/work --train 100 --valid 30 --test 30 --layers JRCWaterHand S1OtsuLabelHand
python -m src.data.stats --root data/work --out data/processed/norm_stats_work.json
python scripts/phase12_unseen.py fetch
python -m app.server
```

Buka http://127.0.0.1:8000. Penjelasan tiap langkah dan masalah yang sering muncul:
[docs/SETUP_REKAN.md](docs/SETUP_REKAN.md). Isi web dan format file unggahan: [app/README.md](app/README.md).
Semua hasil penelitian: [docs/findings.md](docs/findings.md).

## Laporan banjir otomatis

Di Deteksi air → Banjir nyata, tombol "Lihat laporan banjir" membuka laporan satu halaman (bahasa Indonesia, bisa
dicetak). Promptnya dijalankan manual di SAP generative AI hub dengan GPT-5 mini, bukan dipanggil oleh web. AI hanya menyusun
kalimat; angkanya dari peta proyek ini dan diperiksa `src/flood_report.py`. Teks dari SAP tidak ada di repo, jadi hasil
clone menampilkan laporan kalimat baku tanpa AI. Prompt dan cara mengulangnya:
[docs/laporan_sap/PANDUAN.md](docs/laporan_sap/PANDUAN.md).

## Tests

```powershell
python scripts/check_env.py
pytest -q
```

`data/` and `outputs/` can be moved with the `FLOOD_DATA_ROOT` and `FLOOD_OUTPUT_ROOT` environment variables
(training and evaluation scripts only; the website reads the folders in the repo).
