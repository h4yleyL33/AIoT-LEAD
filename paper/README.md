# Manuscripts

Direktori ini menyimpan naskah konferensi format IEEEtran dua kolom beserta hasil kompilasi PDF:

- `paper/main.tex` dan `paper/main.pdf`: naskah lengkap berbahasa Inggris (18 referensi terverifikasi, 5 gambar termasuk diagram arsitektur pipeline).
- `paper/indonesia/lead-gedung.tex` dan `lead-gedung.pdf`: naskah bahasa Indonesia tentang deteksi anomali listrik gedung pada `LEAD1.0-small` (14 referensi).
- `paper/indonesia/simulasi-geothermal.tex` dan `simulasi-geothermal.pdf`: naskah bahasa Indonesia tentang uji transfer ambang dan kalibrasi per aset pada simulasi panas bumi (9 referensi).

Seluruh angka headline di naskah diperiksa otomatis terhadap `results/metrics/*.json` melalui `tests/test_paper_numbers.py`.

## Kompilasi

```powershell
python scripts/build_paper.py
```

Skrip menyalin gambar terbaru dari `results/figures/` ke `paper/figures/`, memvalidasi sitasi/referensi/kurung, mencari `pdflatex` (di PATH atau instalasi TinyTeX lokal), mengompilasi ketiga naskah dalam dua pass, lalu membersihkan file sementara `.aux`, `.log`, dan `.out`.

### Kompilasi via Overleaf

Unggah `paper/main.tex` bersama seluruh isi `paper/figures/` ke Overleaf dan atur `main.tex` sebagai dokumen utama (kelas `IEEEtran` sudah tersedia di Overleaf).

## Gambar yang Disertakan

| File | Skrip Sumber |
|---|---|
| `pipeline_architecture.png` | `src/evaluation/pipeline_diagram.py` |
| `holdout_roc_final.png`, `holdout_pr_final.png` | `src/evaluation/holdout.py` |
| `holdout_calibration_final.png` | `src/evaluation/holdout.py` |
| `shap_global_final.png` | `src/explainability/shap_explain.py` |

## Batasan Klaim

- Tidak mencantumkan perbandingan skor leaderboard Kaggle LEAD1.0 karena split kompetisi tidak tersedia (`BLOCKERS.md` B-001).
- Eksperimen panas bumi menggunakan data **SIMULATED** untuk menguji jalur inferensi dan transfer ambang, bukan data pengukuran lapangan PLTP Kamojang.
