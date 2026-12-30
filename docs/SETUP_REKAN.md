# Setup untuk anggota tim (menjalankan web dan model di laptop sendiri)

Kode ada di GitHub (branch `redesign-web`). Model, cache dan citra **tidak** ada di GitHub karena terlalu besar
(`outputs/`, `data/` dan `*.pt` ada di `.gitignore`). File-file itu dibagikan lewat GitHub Releases sebagai zip.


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

## 3. Unduh dan ekstrak model dan data

Dari [GitHub Releases](https://github.com/kevinaditya5521-bit/flood-segmentation/releases/tag/model-web-v1). Jalankan **di folder `flood-segmentation`**; isi zip sudah memakai jalur
`outputs/...` dan `data/...`, jadi jangan ekstrak ke subfolder baru.

| File | Ukuran | Isi | Perlu? |
|---|---|---|---|
| `model_air_web.zip` | 640 MB | U-Net baru dan SegFormer baru, masing-masing 3 seed | wajib: semua deteksi air |
| `model_rawan_banjir.zip` | 270 MB | model gabungan 8 daerah dan model Demak | wajib: "Uji daerah sendiri" |
| `data_web.zip` | 770 MB | hasil daerah siap pakai, peta kejadian, file contoh | wajib: Daerah rawan banjir, tombol contoh |
| `model_pembanding.zip` | 570 MB | DeepLabV3+ baru dan U-Net awal (E1), pembanding di tabel hasil | tidak, web jalan tanpa ini |

```powershell
foreach ($f in "model_air_web", "model_rawan_banjir", "data_web") {
  curl.exe -L --fail -o "$f.zip" "https://github.com/kevinaditya5521-bit/flood-segmentation/releases/download/model-web-v1/$f.zip"
  tar -xf "$f.zip"
}
```

Citra GeoTIFF mentah tiap daerah (±6 GB) tidak diunggah; hanya perlu kalau mau menghitung ulang daerah siap pakai.

## 4. Data chip Sen1Floods11 (diunduh sendiri dari bucket publik, bukan dari Releases)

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
| Tombol contoh atau kejadian bawaan tidak muncul | `data_web.zip` belum diekstrak |
| "Jalankan ulang (tanpa cache)" pada region gagal | butuh citra mentah daerah, yang tidak diunggah |
| Pasangan radar memberi catatan "tidak ada daerah siap pakai" | sama: air permanen JRC dan filter HAND diambil dari citra mentah daerah |
