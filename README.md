# AIoT-LEAD: Deteksi Anomali Telemetri Energi per Jam

Repositori ini berisi implementasi lengkap sistem deteksi anomali berbasis pembelajaran mesin untuk data telemetri listrik per jam. Alur kerja mencakup audit data, rekayasa fitur kausal, evaluasi *building-disjoint* (holdout dan validasi silang luar 5-lipatan), interpretasi SHAP, simulasi transfer peralatan bantu panas bumi (**SIMULATED**), serta layanan FastAPI dan dashboard monitoring lokal.

Laporan teknis menyeluruh dalam bahasa Indonesia tersedia di [docs/LAPORAN_LENGKAP.md](docs/LAPORAN_LENGKAP.md).

## Hasil Utama

Evaluasi uji dilakukan pada 30 gedung yang tidak masuk data latih maupun validasi (243.684 pembacaan teramati, 5.454 anomali), dengan model dan ambang dibekukan terlebih dahulu pada validasi.

| Metrik | Nilai |
|---|---|
| ROC-AUC (holdout 30 gedung) | 0,9524 (CI 95%: 0,9249 sampai 0,9702) |
| PR-AUC (proporsi anomali 2,24%) | 0,8342 |
| Skor Brier dan ECE (12 kuantil) | 0,00613 dan 0,0005 |
| Recall pada FPR 1% | 0,8089 |
| Presisi dan recall pada ambang 0,1283 | 0,7987 dan 0,7888 |
| Episode terdeteksi | 441 dari 536 (82,28%) |
| Median latensi dan alarm palsu | 1 jam dan 0,056 episode per gedung per hari |
| Validasi silang luar 5-lipatan (200 gedung) | ROC-AUC 0,9427 +/- 0,0080; PR-AUC 0,7673 +/- 0,0203; recall episode 0,8660 +/- 0,0459 |

### Temuan Negatif dan Uji Transfer

- **Pembanding pada validasi:** aturan statistik *rolling z-score* 24 jam hanya mencapai PR-AUC 0,0547 dan Isolation Forest 0,2296, sedangkan model terawasi berbasis pohon mendominasi (Random Forest ROC-AUC 0,9345; HistGBDT 0,9502; XGBoost 0,9562).
- **Fitur kalender saja:** menghasilkan PR-AUC 0,0640, menandakan pola jam/hari saja tidak memadai tanpa dinamika perubahan beban.
- **Pembobotan kelas:** menaikkan skor Brier 3,5 kali lipat hanya untuk tambahan 1,6 poin recall episode, sehingga tidak digunakan.
- **Variasi antargedung:** recall per gedung berkisar antara 0,017 sampai 1,00 (median 0,842), sehingga kinerja perlu dipantau per aset.
- **Simulasi panas bumi (`SIMULATED`):** pada ambang gedung beku (`0,1283`), 0 dari 252 jam gangguan terdeteksi (1 alarm muncul pada jam normal separator) walaupun ROC-AUC separator 0,9536. Dengan kalibrasi kuantil per aset tanpa label (target laju alarm 2%), deteksi meningkat menjadi 34/252 pada model penuh dan 48/252 pada varian 29 fitur bebas skala (recall separator 79,2%). Seluruh sinyal panas bumi adalah simulasi, bukan data pengukuran PLTP Kamojang.

## Cara Menjalankan

Membutuhkan Python 3.12 ke atas (terverifikasi pada Python 3.14.9 di Windows 11). Dataset publik `LEAD1.0-small` berukuran sekitar 58 MB dan diunduh dengan verifikasi checksum SHA-256.

```powershell
git clone https://github.com/h4yleyL33/AIoT-LEAD.git
cd AIoT-LEAD
python -m venv .venv
.venv\Scripts\activate
pip install -r requirements.txt
python scripts/fetch_data.py
python scripts/run_all.py
python -m uvicorn backend.app.main:app --host 127.0.0.1 --port 8000
```

Pipeline lengkap (`scripts/run_all.py`) menjalankan 22 tahap secara berurutan mulai dari audit, EDA, pembentukan fitur, pemisahan gedung, baseline, pelatihan, holdout, 5-fold outer CV, ablasi bebas skala, SHAP, simulasi, diagram pipeline, kompilasi naskah, hingga 79 tes otomatis. Gunakan `--fast` untuk melewati grid penalaan dan eksperimen berat tambahan.

### Utilitas Server di Windows

```powershell
powershell -ExecutionPolicy Bypass -File scripts/setup_web.ps1
powershell -ExecutionPolicy Bypass -File scripts/start_web.ps1
powershell -ExecutionPolicy Bypass -File scripts/smoke_web.ps1
```

Dashboard terbuka di `http://127.0.0.1:8000/` dan dokumentasi Swagger di `http://127.0.0.1:8000/docs`. Untuk menghentikan server, jalankan `powershell -ExecutionPolicy Bypass -File scripts/start_web.ps1 -Stop`.

## Fitur Layanan AIoT (v1.1)

- **Satu jalur fitur tunggal:** pelatihan dan inferensi memanggil fungsi `build_feature_frame` yang sama, diuji kesesuaiannya hingga toleransi $10^{-6}$.
- **Persistensi SQLite WAL dan cached scoring:** pembacaan live, ambang kustom per aset, dan alarm disimpan di `data/live/aiot_runtime.db`.
- **Kalibrasi ambang per aset:** `GET/PUT/DELETE /assets/{id}/threshold` dan `POST /assets/{id}/calibrate` (mode kuantil tanpa label atau $F_\beta$ berlabel).
- **Deteksi drift online:** `GET /live/{id}/drift` menghitung PSI dan uji KS dua sampel terhadap jendela acuan historis.
- **Siklus hidup alarm:** `GET /alerts`, `POST /alerts/{id}/ack`, dan `POST /alerts/{id}/resolve` untuk alarm `ANOMALY` dan `OUTAGE`.
- **Koneksi REST eksternal & keamanan:** konektor API dengan pembatasan SSRF (`/connection/*`) serta autentikasi API key opsional melalui variabel lingkungan `AIOT_API_KEY`.

## Struktur Repositori

| Lokasi | Isi |
|---|---|
| `docs/LAPORAN_LENGKAP.md` | Laporan teknis dan penelitian lengkap (bahasa Indonesia) |
| `docs/ARCHITECTURE.md`, `docs/UPGRADE_DESIGN.md` | Arsitektur sistem dan peta pengembangan 3 tahap |
| `docs/LIVE_API.md`, `docs/KONEKSI_API.md` | Panduan integrasi ingest live dan REST API IoT |
| `PROJECT_PLAN.md`, `PROGRESS.md`, `DECISIONS.md`, `EXPERIMENT_LOG.md`, `BLOCKERS.md` | Rencana CRISP-DM, progres, keputusan desain, log eksperimen, dan kendala |
| `research/crisp_dm/` | Laporan rinci enam fase CRISP-DM (01-06) |
| `src/` | Audit, EDA, fitur kausal, model, evaluasi, SHAP, kalibrasi, drift, simulasi |
| `backend/` | Layanan FastAPI, SQLite WAL, dashboard 7 tampilan SVG, dan pengujian API |
| `results/` | Metrik JSON, tabel CSV/MD, grafik PNG (termasuk `pipeline_architecture.png`), prediksi |
| `paper/` | Naskah IEEE utama (`main.tex`, `main.pdf`) dan dua naskah bahasa Indonesia di `paper/indonesia/` |
| `notebooks/`, `scripts/`, `tests/` | Notebook eksplorasi/Kaggle, skrip otomatisasi, dan 79 pengujian otomatis |

## Batas Penggunaan

Hasil pemodelan berlaku pada subset publik `LEAD1.0-small` dan skema pemisahan gedung yang digunakan. Data panas bumi bersifat sintetis untuk menguji perpindahan ambang dan jalur inferensi, bukan bukti performa lapangan. Ketentuan lisensi dataset pihak ketiga tercantum di [data/README.md](data/README.md).
