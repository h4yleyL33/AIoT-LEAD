# Project Plan: AIoT Energy Anomaly Detection (CRISP-DM)

**Proyek:** Deteksi anomali berbasis AIoT pada telemetri energi listrik per jam dan uji transfer ke simulasi peralatan bantu pembangkit panas bumi.  
**Repositori:** `https://github.com/h4yleyL33/AIoT-LEAD.git`

---

## 1. Ruang Lingkup

Membangun dan memvalidasi sistem deteksi anomali secara menyeluruh dari audit data hingga layanan API dan dashboard lokal mengikuti enam fase CRISP-DM. Model pembelajaran mesin dilatih dan dievaluasi pada data publik beranotasi nyata (`LEAD1.0-small`). Modul panas bumi memakai sinyal simulasi yang diberi label eksplisit `SIMULATED` untuk menguji konsistensi jalur inferensi dan transfer ambang, bukan sebagai pengukuran lapangan PLTP Kamojang.

## 2. Aturan Integritas Penelitian

1. Setiap angka yang dilaporkan berasal dari artefak JSON atau CSV di bawah `results/` yang dihasilkan langsung oleh skrip dalam repositori ini.
2. Seluruh sinyal sintetis panas bumi ditandai `SIMULATED` pada kode, nama file, grafik, tabel, dan teks laporan.
3. Tidak ada klaim perbandingan leaderboard Kaggle karena split kompetisi tidak tersedia (`BLOCKERS.md` B-001).
4. Semua referensi pustaka pada naskah berasal dari publikasi yang terverifikasi.
5. Model utama selalu dibandingkan berdampingan dengan baseline statistik, unsupervised, linear, dan ansambel pohon lain.

## 3. Pertanyaan Penelitian

| ID | Pertanyaan | Tahap |
|---|---|---|
| RQ1 | Sejauh mana anotasi anomali LEAD1.0 dapat dipisahkan dari kondisi normal menggunakan fitur kausal per aset? | M4 / M5 |
| RQ2 | Apakah XGBoost mengungguli pembanding statistik, unsupervised, linear, dan tree ensemble lain pada protokol building-disjoint? | M4 / M5 |
| RQ3 | Keluarga fitur mana yang paling menentukan sinyal anomali (level, deviasi, dinamika, volatilitas, ketersediaan, kalender)? | M5 (ablasi & SHAP) |
| RQ4 | Bagaimana pengaruh pemilihan ambang operasi terhadap keseimbangan presisi, recall, latensi, dan alarm palsu? | M5 |
| RQ5 | Apakah model dan ambang gedung dapat ditransfer langsung ke sinyal peralatan bantu panas bumi simulasi, dan sejauh mana kalibrasi per aset membantu? | M8 |

## 4. Kriteria Keberhasilan

| Kriteria | Target | Verifikasi |
|---|---|---|
| Reprodusibilitas | Eksekusi ulang menghasilkan metrik identik pada seed tetap | `scripts/run_all.py` |
| Bebas kebocoran | Fitur pada waktu t hanya bergantung pada data <= t | `tests/test_features_no_leakage.py` |
| Diskriminasi | ROC-AUC holdout dengan CI bootstrap 95% + 5-fold outer CV | `results/metrics/holdout_test_final.json`, `multisplit_cv.json` |
| Perbandingan baseline | XGBoost dibandingkan terhadap 6 pembanding pada split identik | `results/tables/extended_baselines_val.csv` |
| Kalibrasi | Skor Brier, ECE, dan kurva reliabilitas dilaporkan | `results/figures/holdout_calibration_final.png` |
| Layanan API & AIoT | Kontrak endpoint, persistensi SQLite, drift, kalibrasi, dan alert lulus uji | `pytest backend/tests tests` |
| Dashboard | Menampilkan prediksi langsung dari API tanpa angka hardcoded | `node tests/dashboard-smoke.cjs` + `scripts/smoke_web.ps1` |
| Simulasi | Deterministik pada seed dan bertanda `SIMULATED` | `tests/test_simulation.py` |
| Naskah | Angka headline sinkron dengan artefak JSON dan terkompilasi ke PDF | `scripts/build_paper.py`, `tests/test_paper_numbers.py` |

## 5. Tahapan CRISP-DM

- **Fase 1 - Business Understanding (M1):** perumusan masalah, KPI, model biaya FN:FP, dan batasan ruang lingkup (`research/crisp_dm/01_business_understanding.md`).
- **Fase 2 - Data Understanding (M2):** pengunduhan terverifikasi SHA-256, audit data, dan 8 grafik EDA (`research/crisp_dm/02_data_understanding.md`).
- **Fase 3 - Data Preparation (M3):** kontrak fitur kausal 34 fitur, grid reindexing per jam, pemisahan 140/30/30 per gedung, dan uji pemotongan riwayat (`research/crisp_dm/03_data_preparation.md`).
- **Fase 4 - Modeling (M4):** baseline pembanding, grid deterministik 6 kandidat, pelatihan XGBoost, ablasi keluarga fitur dan varian 29 fitur bebas skala (`research/crisp_dm/04_modeling.md`).
- **Fase 5 - Evaluation (M5):** evaluasi holdout tunggal, 5-fold outer CV, kalibrasi, SHAP, dan analisis heterogenitas per gedung (`research/crisp_dm/05_evaluation.md`).
- **Fase 6 - Deployment (M6-M8):** layanan FastAPI dengan SQLite WAL, live tail, impor CSV, konektor REST eksternal, kalibrasi ambang per aset, deteksi drift PSI/KS, manajemen alarm, dashboard 7 tampilan, serta modul simulasi panas bumi (`research/crisp_dm/06_deployment.md`).
- **Dokumentasi & Publikasi (M9-M10):** naskah IEEE bahasa Inggris dan dua naskah bahasa Indonesia terkompilasi ke PDF, laporan lengkap, dan 79 tes otomatis.

## 6. Protokol Evaluasi

- **Split utama:** building-disjoint 140 latih / 30 validasi / 30 uji (seed 42), seimbang menurut laju anomali per gedung.
- **Validasi silang luar:** 5-fold outer building-disjoint CV di seluruh 200 gedung (40 gedung uji tak terlihat per fold).
- **Metrik utama:** ROC-AUC dan PR-AUC, dilengkapi Brier, ECE, recall@FPR 1%, event recall, median latensi deteksi, dan alarm palsu per gedung per hari.
- **Data hilang:** baris tanpa `meter_reading` dikeluarkan dari pelatihan dan metrik, lalu dipisahkan sebagai kelas alarm `OUTAGE` saat serving (`DECISIONS.md` D-011).

## 7. Daftar Risiko

| ID | Risiko | Dampak | Mitigasi |
|---|---|---|---|
| R1 | Split kompetisi Kaggle tidak tersedia | Tidak ada skor leaderboard | Gunakan `LEAD1.0-small` nyata dan nyatakan secara eksplisit |
| R2 | Noise anotasi label | Membatasi AUC maksimum | Laporkan heterogenitas per gedung dan batasan label |
| R3 | Penurunan performa pada gedung baru | AUC lebih rendah dari random split | Memang skenario nyata; dilaporkan apa adanya |
| R4 | Kebocoran data temporal | Evaluasi tidak valid | Fitur `shift(1)` dan uji truncasi otomatis |
| R5 | Overfitting hiperparameter | Estimasi terlalu optimistis | Seleksi hanya pada validasi; test disentuh sekali |
| R6 | Data simulasi dianggap data asli | Kesalahan ilmiah | Penandaan `SIMULATED` di kode, payload, grafik, dan naskah |

## 8. Peta Direktori

```text
README.md                 ringkasan proyek dan cara menjalankan
PROJECT_PLAN.md           rencana kerja CRISP-DM
PROGRESS.md               status progres dan riwayat pembaruan
DECISIONS.md              catatan keputusan arsitektur dan metode
EXPERIMENT_LOG.md         rekam eksperimen, seed, dan metrik
BLOCKERS.md               ketergantungan eksternal
data/                     asal data dan artefak data (diabaikan git)
src/                      pipeline data, fitur, model, evaluasi, kalibrasi, drift, simulasi
backend/                  layanan FastAPI, SQLite WAL, dashboard, tes API
docs/                     laporan lengkap, arsitektur, desain upgrade, panduan API
research/crisp_dm/        laporan rinci enam fase CRISP-DM
results/                  metrik JSON, tabel CSV/MD, grafik PNG, prediksi
paper/                    naskah IEEE (EN & ID) beserta PDF
notebooks/                notebook ringkasan dan eksekusi Kaggle
tests/                    pengujian unit, kebocoran, inferensi, naskah, simulasi
scripts/                  orkestrasi pipeline, kompilasi PDF, utilitas server Windows
```
