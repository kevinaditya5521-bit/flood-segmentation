# Panduan melatih model radar

Tujuannya model deteksi air khusus radar yang sebaik mungkin. Model lama (E1–E7) dan web tidak disentuh.

## Pilihan 1: Kaggle (disarankan)

Data sekitar 6 GB diunduh langsung oleh Kaggle, jadi tidak memakai internet rumah, dan laptop boleh dimatikan.

1. Masuk ke kaggle.com. Akun harus sudah verifikasi nomor HP, karena tanpa itu GPU dan Internet tidak bisa dinyalakan.
2. **Create → New Notebook**, lalu **File → Import Notebook**, pilih `radar_optimal_kaggle.ipynb` dari folder ini.
3. Di panel kanan **Settings**: **Accelerator = GPU T4 x2**, **Internet = On**.
4. Jalankan sel 1 sampai 3. Sel 3 adalah uji singkat; kalau berakhir dengan tulisan `Saved ...`, semuanya aman.
5. Klik **Save Version → Save & Run All (Commit) → Save**. Setelah itu halaman boleh ditutup.
6. Setelah selesai, buka versi itu → tab **Output** → unduh `hasil/hasil_radar_optimal.zip`.

Kalau berhenti sebelum selesai: buka notebook, **Add Input** → pilih output versi sebelumnya, lalu Save & Run All lagi.
Latihan yang sudah selesai tidak diulang.

## Pilihan 2: laptop sendiri (RTX 4050)

Di PowerShell, dari folder proyek. Tutup dulu server web supaya memori GPU cukup.

```powershell
.venv\Scripts\python training\radar_optimal\radar_opt.py prep
```

```powershell
.venv\Scripts\python training\radar_optimal\radar_opt.py search
```

```powershell
.venv\Scripts\python training\radar_optimal\radar_opt.py final
```

`search` boleh dihentikan dengan Ctrl+C dan dijalankan lagi; hanya latihan yang sedang berjalan yang diulang.
Kalau muncul `out of memory`, tambahkan `--batch 8`.

## Yang dikerjakan

| Langkah | Teknik yang dicoba |
|---|---|
| Awal | U-Net, encoder ResNet50 yang sudah dilatih di Sentinel-1, learning rate encoder kecil, pemanasan, EMA |
| 1 | Augmentasi radar: skala, speckle, geser dB, separuh potongan diambil di sekitar air |
| 2 | Loss: Focal Tversky atau Lovász |
| 3 | Latihan awal dengan chip berlabel otomatis, lalu diperhalus dengan label tangan |
| 4 | Arsitektur: DeepLabV3+, U-Net++ (encoder sama), atau SegFormer-B2 |
| Akhir | Gabungan 3 seed, rata-rata 8 arah (TTA), ambang dari data validasi |

Teknik disimpan hanya kalau rata-rata IoU **validasi** naik minimal 0,003. Input ketinggian lahan belum termasuk.

Total ada 8 percobaan, masing-masing 3 seed. SegFormer memakai bobot awal ImageNet, karena bobot Sentinel-1 hanya tersedia
untuk ResNet50. Jadi kalau SegFormer kalah, sebagian penyebabnya bisa bobot awal, bukan arsitekturnya saja.

## Pembagian data

| Kelompok | Chip | Dipakai untuk |
|---|---|---|
| Latih, label tangan | 235 | latihan |
| Latih, label otomatis | sampai 2.920 | latihan awal saja (maks. 400 per negara, tanpa Bolivia) |
| Validasi | 83 | memilih teknik dan ambang |
| Uji | 128 | dibuka sekali di akhir; termasuk 30 chip uji lama dan 45 chip "belum pernah dilihat" |

Chip label otomatis yang bertumpuk di peta dengan chip validasi atau uji dibuang.

## Membaca hasil

- `hasil_percobaan.csv`: tabel **semua** percobaan (IoU, F1, precision, recall di validasi dan uji), siap untuk PPT. Bisa dibuka di Excel.
- `search.json`: skor validasi tiap teknik.
- `*-s0.json` dan seterusnya: riwayat tiap latihan, bisa dijadikan grafik.
- `final_test.json`: skor uji. `project_test30` dan `unseen45` bisa dibandingkan dengan E1 (0,52 dan 0,59).
- Pemenang dipilih dari skor **validasi**. Kalau percobaan lain kebetulan lebih tinggi di data uji, pemenangnya tetap tidak diganti.
- Jangan mengubah teknik setelah melihat skor uji, karena skornya jadi tidak bisa dipercaya lagi.
