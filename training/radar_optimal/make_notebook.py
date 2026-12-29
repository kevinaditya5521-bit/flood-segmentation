"""Write radar_optimal_kaggle.ipynb from radar_opt.py, so the notebook always holds the same code.

    python training/radar_optimal/make_notebook.py
"""

from pathlib import Path

import nbformat as nbf

HERE = Path(__file__).parent


def build() -> nbf.NotebookNode:
    md, code = nbf.v4.new_markdown_cell, nbf.v4.new_code_cell
    run = "!python radar_opt.py {} --data /tmp/radar_data --out /kaggle/working/hasil"
    nb = nbf.v4.new_notebook(cells=[
        md("# FloodLens: model deteksi air khusus radar\n\n"
           "Sebelum mulai, di panel kanan (**Settings**): **Accelerator = GPU T4 x2** dan **Internet = On**.\n\n"
           "Coba dulu sampai sel 3 (uji singkat). Kalau aman, klik **Save Version → Save & Run All (Commit)**, lalu laptop boleh dimatikan."),
        md("## 1. Pasang pustaka"),
        code("!pip install -q segmentation-models-pytorch==0.5.0 rasterio\n"
             "import torch\n"
             "assert torch.cuda.is_available(), 'GPU belum aktif: Settings > Accelerator > GPU T4 x2'\n"
             "print(torch.__version__, torch.cuda.get_device_name(0))"),
        md("## 2. Kode latihan"),
        code("%%writefile radar_opt.py\n" + (HERE / "radar_opt.py").read_text(encoding="utf-8")),
        md("## 3. Uji singkat\n\nHanya memastikan semuanya jalan. Skornya tidak berarti karena datanya cuma beberapa chip."),
        code("!python radar_opt.py smoke --data /tmp/radar_data --out /tmp/hasil"),
        md("## 4. Unduh semua data"),
        code(run.format("prep")),
        md("## 5. Lanjutan dari sesi sebelumnya (opsional)\n\n"
           "Kalau sesi lama berhenti sebelum selesai, tambahkan output-nya lewat **Add Input**. Tanpa itu, sel ini tidak melakukan apa-apa."),
        code("import shutil\nfrom pathlib import Path\n"
             "out = Path('/kaggle/working/hasil'); out.mkdir(parents=True, exist_ok=True)\n"
             "for f in Path('/kaggle/input').rglob('*'):\n"
             "    if f.parent.name == 'hasil' and f.suffix in ('.pth', '.json') and not (out / f.name).exists():\n"
             "        shutil.copy(f, out / f.name); print('dipakai lagi:', f.name)"),
        md("## 6. Latihan: teknik ditambah satu per satu\n\nHanya teknik yang menaikkan skor **validasi** yang disimpan."),
        code(run.format("search") + " --hours 9"),
        md("## 7. Hasil akhir\n\nPemenang ditetapkan dari skor validasi. Setelah itu data uji dibuka sekali, dan semua percobaan dinilai untuk tabel di PPT.\n\nUnduh `hasil/hasil_radar_optimal.zip` dari tab **Output**."),
        code(run.format("final")),
    ])
    nb.metadata["kernelspec"] = {"name": "python3", "display_name": "Python 3", "language": "python"}
    for i, c in enumerate(nb.cells):
        c["id"] = f"cell-{i}"
    return nb


if __name__ == "__main__":
    nbf.write(build(), HERE / "radar_optimal_kaggle.ipynb")
    print("written", HERE / "radar_optimal_kaggle.ipynb")
