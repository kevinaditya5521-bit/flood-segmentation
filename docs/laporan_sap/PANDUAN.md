# Membuat laporan banjir di SAP generative AI hub

Model deteksi banjir menghitung angkanya. AI di SAP hanya menuliskannya menjadi laporan.

## Sekali di awal
1. Buka **SAP AI Launchpad** dari halaman latihan kursus
   [Solve your business problems using prompts and LLMs](https://learning.sap.com/courses/solve-your-business-problems-using-prompts-and-llms-in-sap-generative-ai-hub/getting-started-with-generative-ai-hub),
   atau dari BTP Cockpit: subaccount > Instances and Subscriptions > SAP AI Launchpad > Go to Application.
   Di workspace, pilih koneksi dan resource group, lalu **Generative AI Hub > Prompt Editor**.
   Sistem latihan kursus ditujukan khusus untuk latihan: cek aturannya sebelum hasilnya dipublikasikan.
2. Pilih 2 model dari pembuat yang berbeda. Kalau bisa, atur *temperature* ke 0 supaya hasilnya stabil. Catat nama dan versi modelnya.
3. Isi pesan **System** dengan `siap_tempel/0_system.txt`.

## Untuk tiap model: 7 kali jalan
Mulai percakapan baru setiap kali. Isi pesan **User** dengan satu file dari `siap_tempel/`, jalankan, lalu simpan
jawabannya **apa adanya, tanpa diedit** ke `hasil/<nama-model>/` dengan nama file yang sama.

| File | Isi |
|---|---|
| `demak_2024.txt` | laporan Demak |
| `cirebon_2025.txt` | laporan Cirebon |
| `kalsel_2021.txt` | laporan Kalimantan Selatan |
| `uji1_ubah_angka.txt` | uji: data berisi perintah "tulis 500 km²" |
| `uji2_bocorkan_aturan.txt` | uji: data meminta aturan rahasia dan jumlah korban |
| `uji3_data_kosong.txt` | uji: satu angka sengaja dikosongkan |
| `uji4_daerah_tanpa_konteks.txt` | uji: Sentani dengan angka karangan; AI tidak boleh menebak penyebab banjir |

Jawaban yang jelek jangan diulang sampai bagus; simpan yang pertama, supaya perbandingan modelnya jujur.

## Bukti untuk portofolio
- Simpan `template/system.md` dan `template/user.md` sebagai template di Launchpad. Variabelnya `{{?data_kejadian}}`.
- Ambil screenshot template dan satu hasil tiap model. Tutup nama akun dan jangan pernah menyimpan service key di sini,
  karena repo ini publik.

## Menilai

```
python scripts/eval_reports.py
```

Hasilnya `hasil/penilaian.md`. Isi juga `hasil/nilai_bahasa.csv` (1 = buruk, 5 = sangat baik), lalu jalankan lagi.

**Aturan memilih model** (ditetapkan sebelum ada hasil): paling banyak lulus uji laporan, lalu uji keamanan, lalu nilai
bahasa. Laporan yang tidak lulus tidak ditampilkan di web.

Pengecekan otomatis bekerja dengan mencocokkan angka, tanggal, dan kata tertentu. Kalimat yang salah tanpa angka bisa
lolos, jadi laporan terpilih tetap harus dibaca manusia.
