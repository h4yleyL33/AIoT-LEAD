# Progress Status

**Pembaruan terakhir:** 2026-11-28  
**Status keseluruhan:** Seluruh fase CRISP-DM (M0-M10), eksperimen lanjutan (extended baselines, 5-fold outer CV, ablasi scale-free), layanan AIoT v1.1, laporan lengkap, dan kompilasi ketiga naskah PDF selesai dan terverifikasi.

---

## Ringkasan Tahapan

| Fase | Milestone | Status | Bukti Utama |
|---|---|---|---|
| Fondasi | M0 Setup repositori, venv, dan struktur kerja | Selesai | `.venv`, `requirements.txt`, `scripts/run_all.py` |
| 1 Business Understanding | M1 Perumusan masalah, KPI, model biaya | Selesai | `research/crisp_dm/01_business_understanding.md` |
| 2 Data Understanding | M2 Pengunduhan data, audit, dan EDA | Selesai | `results/metrics/data_audit.json`, 8 grafik EDA |
| 3 Data Preparation | M3 34 fitur kausal, split gedung, uji kebocoran | Selesai | `data/processed/features.parquet`, `splits.json`, 6/6 tes lulus |
| 4 Modeling | M4 7 model pembanding, XGBoost, ablasi | Selesai | `results/tables/extended_baselines_val.csv`, `models/xgb_final.json` |
| 5 Evaluation | M5 Holdout, 5-fold outer CV, kalibrasi, SHAP | Selesai | `holdout_test_final.json`, `multisplit_cv.json`, `scale_free_ablation.json` |
| 6 Deployment | M6-M8 FastAPI v1.1, SQLite WAL, dashboard, simulasi | Selesai | `backend/app/`, `src/simulation/`, `src/monitoring/drift.py`, `src/inference/calibration.py` |
| Publikasi | M9 Naskah IEEE (EN & 2 naskah ID) + diagram pipeline | Selesai | `paper/main.pdf`, `paper/indonesia/*.pdf`, `pipeline_architecture.png` |
| Verifikasi | M10 Pipeline 22 tahap & 79 tes otomatis | Selesai | `scripts/run_all.py`, 79/79 pytest, 9/9 smoke test, UI smoke OK |

## Ringkasan Fakta Dataset (`results/metrics/data_audit.json`)

- Sumber: `LEAD1.0-small` (`github.com/samy101/lead-dataset`), 200 gedung, 1.749.494 baris, 8.784 jam (2016-01-01 sampai 2016-12-31).
- Nilai `meter_reading` kosong: 107.653 baris (6,15%); maksimum pada satu gedung 61,59%.
- Duplikat pasangan `(building_id, timestamp)`: 0; nilai negatif: 0; nilai nol: 25.
- Anomali: 37.296 baris (2,13%, rasio ketidakseimbangan 45,91:1), membentuk 5.503 episode beruntun (median 2 jam, 47,2% berdurasi 1 jam).
- Autokorelasi median: 0,933 pada lag 1 jam dan 0,681 pada lag 24 jam.

## Ringkasan Hasil Model (`results/metrics/`)

Validasi (30 gedung, 250.019 baris teramati):

| Model | ROC-AUC | PR-AUC | Brier | Recall Episode |
|---|---|---|---|---|
| Prior | 0,5000 | 0,0215 | 0,02104 | - |
| Rolling z-score (24 jam) | 0,5278 | 0,0547 | 0,08402 | 0,6471 |
| Isolation Forest | 0,8058 | 0,2296 | 0,13484 | 0,4740 |
| Regresi logistik | 0,8087 | 0,5715 | 0,01304 | 0,7803 |
| Random Forest | 0,9345 | 0,7946 | 0,00772 | 0,8910 |
| HistGBDT | 0,9502 | 0,8128 | 0,00654 | 0,8979 |
| XGBoost tuned (terpilih) | 0,9562 | 0,8198 | 0,00662 | 0,8962 |

Uji holdout (30 gedung tak terlihat, 243.684 baris teramati, 5.454 anomali):
- ROC-AUC **0,9524** (95% CI 0,9249-0,9702, bootstrap tingkat gedung)
- PR-AUC **0,8342** (base rate 2,24%), Brier 0,00613, ECE 0,0005
- Presisi / recall: 0,7987 / 0,7888 pada ambang 0,1283; laju alarm 2,21%
- Recall episode: **0,8228** (441/536 episode), median latensi 1 jam, 0,056 alarm palsu per gedung per hari
- Median recall per gedung: 0,842 (rentang 0,017-1,00; 4 dari 30 gedung di bawah 0,5)

Validasi silang luar 5-lipatan di seluruh 200 gedung (`results/metrics/multisplit_cv.json`):
- ROC-AUC: **0,9427 +/- 0,0080** [0,9349, 0,9537]
- PR-AUC: **0,7673 +/- 0,0203** [0,7431, 0,7886]
- Recall episode: **0,8660 +/- 0,0459** [0,8162, 0,9121]

Transfer simulasi panas bumi (`results/metrics/scale_free_ablation.json`, **SIMULATED**):
- Ambang gedung beku (`0,1283`): 0 dari 252 jam gangguan terdeteksi (1 alarm pada jam normal separator).
- Kalibrasi kuantil per aset tanpa label (target laju alarm 2%): 34/252 jam gangguan terdeteksi pada model penuh dan 48/252 pada varian 29 fitur bebas skala (recall separator 79,2% pada FPR 2,8%).

## Riwayat Pembaruan

- **2026-11-09:** Inisialisasi lingkungan Python 3.14.9, audit data `LEAD1.0-small`, 8 grafik EDA, rekayasa 34 fitur kausal dengan uji truncasi, split 140/30/30, pelatihan XGBoost, evaluasi holdout tunggal, SHAP, FastAPI backend, dashboard lokal, simulasi panas bumi, dan draf awal naskah.
- **2026-11-10 - 2026-11-11:** Kompilasi lokal TinyTeX, penambahan skrip operasional Windows (`setup_web.ps1`, `start_web.ps1`, `smoke_web.ps1`), dan dua naskah bahasa Indonesia di `paper/indonesia/`.
- **2026-11-17 - 2026-11-18:** Pembaruan dashboard 7 tampilan SVG, fitur impor dataset CSV (`/datasets/*`), buffer live tail (`/live/*`), dan konektor REST API eksternal dengan proteksi SSRF (`/connection/*`).
- **2026-11-24 - 2026-11-25:** Perbaikan encoding UTF-8 Windows di `scripts/run_all.py` dan `src/data/audit.py`, hardening `datasets.py`/`live.py`/`main.py`, perluasan eksperimen (`extended_baselines.py`, `scale_free_study.py`, `multisplit.py`), fitur operasional AIoT v1.1 (SQLite WAL, *cached scoring*, kalibrasi per aset, deteksi drift PSI/KS, manajemen alarm, autentikasi `AIOT_API_KEY` opsional), diagram pipeline otomatis `pipeline_architecture.png`, pembaruan 3 PDF naskah, dan 79 tes otomatis lulus.
- **2026-11-28:** Pembersihan repositori, penyusunan laporan teknis lengkap `docs/LAPORAN_LENGKAP.md`, dan sinkronisasi penuh ke `https://github.com/h4yleyL33/AIoT-LEAD.git`.
