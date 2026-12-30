# Setup untuk anggota tim (menjalankan web dan model di laptop sendiri)

Kode ada di GitHub (branch `redesign-web`). Model, cache dan citra **tidak** ada di GitHub karena terlalu besar
(`outputs/`, `data/` dan `*.pt` ada di `.gitignore`). File-file itu dibagikan lewat Google Drive sebagai zip.

Link folder Google Drive: **DRIVE_LINK**

## 1. Ambil kode

```powershell
git clone https://github.com/kevinaditya5521-bit/flood-segmentation.git
cd flood-segmentation
git checkout redesign-web
```

Buat branch sendiri untuk perubahanmu (`git checkout -b nama-fitur`), lalu push branch itu dan buka pull request.

## 2. Python dan paket (Python 3.11)

```powershell
py -3.11 -m venv .venv
.venv\Scripts\Activate.ps1
python -m pip install --upgrade pip
```

Punya GPU NVIDIA:

```powershell
pip install torch==2.14.1 torchvision==0.29.1 --index-url https://download.pytorch.org/whl/cu126
```

Tanpa GPU (model tetap jalan, hanya lebih lambat):

```powershell
pip install torch==2.14.1 torchvision==0.29.1 --index-url https://download.pytorch.org/whl/cpu
```

Lalu:

```powershell
pip install -r requirements.txt
pip install -e .
```

## 3. Unduh dan ekstrak zip dari Google Drive

Ekstrak **di folder `flood-segmentation`** (folder repo). Isi zip sudah memakai jalur `outputs/...` dan `data/...`,
jadi jangan ekstrak ke subfolder baru.

| Zip | Ukuran | Isi | Perlu? |
|---|---|---|---|
| `paket1_model_deteksi_air.zip` | ±1,4 GB | 21 checkpoint E1–E7 (`outputs/e*/best.pt`), `outputs/results.csv` | hanya untuk mengulang percobaan lama; web tidak lagi memakainya |
| `paket2_model_rawan_banjir_dan_cache.zip` | ±2,2 GB | model kerentanan, model riwayat per daerah, cache "Uji daerah baru" (`outputs/regions`), `data/regions/*/region.json` | wajib: "Uji daerah baru" |
| `paket4_contoh_dan_kejadian.zip` | ±0,3 GB | file contoh "Uji daerah sendiri", peta kejadian bawaan, potongan radar contoh, hasil contoh yang tersimpan | wajib: tombol contoh dan "Kejadian tersimpan" |
| `paket3_opsional_citra_region.zip` | ±5,9 GB | citra GeoTIFF semua region (`data/regions/*/*.tif`) | tidak diunggah; minta ke Kevin hanya kalau mau menghitung ulang region (tombol hitung ulang / mengubah pipeline region) |

**Belum ada di ketiga zip itu (Desember 2026):** model web yang baru, yaitu 6 file `outputs/radar_optimal/{unet,segformer}-radar-bce_dice-weak-s{0,1,2}.pth`
(±690 MB), dan peta barunya di `outputs/web_unet/` dan `outputs/regions_unet/`. Minta ke Kevin.

```powershell
tar -xf paket1_model_deteksi_air.zip
tar -xf paket2_model_rawan_banjir_dan_cache.zip
tar -xf paket4_contoh_dan_kejadian.zip
```

## 4. Data chip Sen1Floods11 (diunduh sendiri dari bucket publik, tidak perlu Drive)

```powershell
python scripts/fetch_subset.py --out data/work --train 100 --valid 30 --test 30 --layers JRCWaterHand S1OtsuLabelHand
python -m src.data.stats --root data/work --out data/processed/norm_stats_work.json
python scripts/phase12_unseen.py fetch
```

Yang pertama ±600 MB (chip uji "Coba model"), yang terakhir ±170 MB (chip "Belum pernah dilihat").

## 5. Cek dan jalankan

```powershell
python scripts/check_env.py
pytest -q
python -m app.server --warm unet_radar segformer_radar
```

Buka http://127.0.0.1:8000. Model berjalan di laptopmu sendiri; pengunjung web tidak perlu mengunduh apa pun.

Catatan: jangan jalankan `python -m app.build_assets` tanpa argumen; perintah itu menimpa `app/static/assets/`
yang sudah ada di git.

## Kalau ada masalah

| Gejala | Penyebab |
|---|---|
| Web terbuka, tapi modelnya tidak bisa dijalankan | zip diekstrak ke subfolder; harus ada `outputs/radar_optimal/unet-radar-bce_dice-weak-s0.pth` langsung di folder repo |
| "Uji daerah sendiri" tidak ada di web | masih di branch `main`; jalankan `git checkout redesign-web` |
| Tombol contoh atau kejadian bawaan tidak muncul | `paket4` belum diekstrak |
| "Jalankan ulang (tanpa cache)" pada region gagal | butuh citra region (`paket3`), yang tidak diunggah |
| Pasangan radar memberi catatan "tidak ada daerah siap pakai" | sama: air permanen JRC dan filter HAND diambil dari `paket3` |
