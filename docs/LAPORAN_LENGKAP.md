# Laporan Lengkap Penelitian dan Pengembangan Sistem AIoT-LEAD

**Judul:** Deteksi Anomali Konsumsi Listrik per Jam pada Gedung Komersial Berbasis XGBoost Kausal dan Uji Transfer pada Simulasi Peralatan Bantu Panas Bumi  
**Repositori:** `https://github.com/h4yleyL33/AIoT-LEAD.git`  
**Metodologi:** CRISP-DM (6 Fase)

---

## 1. Ringkasan Eksekutif

Sistem pemantauan berbasis AIoT untuk peralatan energi menghadapi dua tantangan mendasar: kejadian gangguan sangat jarang dibandingkan kondisi operasi normal, dan data deret waktu per jam memiliki autokorelasi tinggi sehingga pembagian data acak per baris mudah menimbulkan kebocoran informasi (*data leakage*).

Penelitian ini merancang, mengimplementasikan, dan menguji pipeline deteksi anomali secara menyeluruh pada dataset nyata **LEAD1.0-small** (1.749.494 pembacaan listrik per jam dari 200 gedung komersial, prevalensi anomali 2,13%), dilanjutkan dengan pengujian transfer pada sinyal **SIMULASI** empat peralatan bantu pembangkit panas bumi serta pembangunan layanan operasional FastAPI v1.1.

Seluruh angka dalam laporan ini berasal langsung dari artefak JSON dan CSV pada direktori `results/`. Ringkasan capaian utama:
- **Holdout 30 gedung tak terlihat (sekali uji):** ROC-AUC **0,9524** (selang kepercayaan 95% bootstrap tingkat gedung: 0,9249-0,9702), PR-AUC **0,8342** (base rate 2,24%), skor Brier **0,00613**, ECE **0,0005**, recall episode **82,28%** (441 dari 536 episode) dengan median latensi **1 jam** dan alarm palsu **0,056** episode per gedung per hari.
- **Validasi silang luar 5-lipatan di seluruh 200 gedung:** ROC-AUC **0,9427 +/- 0,0080**, PR-AUC **0,7673 +/- 0,0203**, dan recall episode **0,8660 +/- 0,0459**.
- **Perbandingan 7 model validasi:** XGBoost (`0,9562` ROC-AUC, `0,8198` PR-AUC) mengungguli aturan statistik *rolling z-score* (`0,5278` / `0,0547`), Isolation Forest (`0,8058` / `0,2296`), regresi logistik (`0,8087` / `0,5715`), Random Forest (`0,9345` / `0,7946`), dan HistGBDT (`0,9502` / `0,8128`).
- **Uji transfer simulasi panas bumi (`SIMULATED`):** ambang gedung beku (`0,1283`) mendeteksi **0 dari 252** jam gangguan walaupun ROC-AUC separator mencapai 0,9536. Penerapan **kalibrasi kuantil per aset tanpa label** (target laju alarm 2%) menaikkan deteksi menjadi **34/252** pada model penuh dan **48/252** pada varian 29 fitur bebas skala (recall separator 79,2% pada FPR 2,8%).
- **Sistem AIoT lokal v1.1:** layanan FastAPI dengan satu jalur pembentuk fitur tunggal (konsistensi *train/serve* teruji sampai $10^{-6}$), persistensi SQLite WAL, *cached scoring*, kalibrasi ambang per aset (resolusi penuh tanpa *stride*), deteksi *drift* PSI/KS, manajemen siklus alarm, konektor REST dengan proteksi SSRF, kompresi GZip serta header keamanan HTTP, dashboard 7 tampilan dengan *Theater Seat Map* dan komposer pembacaan visual tanpa ketik, serta **80 pengujian otomatis** yang seluruhnya lulus.

---

## 2. Karakteristik Dataset dan Audit Data

Audit otomatis (`python -m src.data.audit`, keluaran di `results/metrics/data_audit.json`) mencatat properti berikut pada `LEAD1.0-small`:

| Parameter Audit | Nilai Terukur |
|---|---|
| Jumlah baris | 1.749.494 |
| Jumlah gedung | 200 |
| Rentang waktu | 2016-01-01 sampai 2016-12-31 (8.784 jam) |
| Duplikat `(building_id, timestamp)` | 0 |
| Pembacaan kosong (`meter_reading = NaN`) | 107.653 (6,15%; terburuk 61,59% pada 1 gedung) |
| Nilai negatif / nilai nol | 0 / 25 |
| Jumlah pembacaan anomali | 37.296 (2,13%, rasio ketidakseimbangan 45,91:1) |
| Episode anomali beruntun | 5.503 episode (median 2 jam, maks 167 jam, 47,2% berdurasi 1 jam) |
| Autokorelasi median lag-1 / lag-24 jam | 0,933 / 0,681 |

Dua temuan audit membentuk desain utama pipeline:
1. **Autokorelasi lag-1 sebesar 0,933** menjadikan pembagian acak per baris tidak valid. Pemisahan wajib dilakukan per gedung (*building-disjoint*): 140 gedung latih, 30 validasi, dan 30 uji dengan laju anomali seimbang (2,162%, 2,049%, dan 2,072%).
2. **Tidak ada satu pun baris kosong yang dilabeli anomali** (0 dari 107.653). Jika baris kosong dipertahankan saat pelatihan, model belajar aturan keliru bahwa sensor mati berarti normal. Oleh karena itu, pelatihan dan metrik hanya menghitung baris teramati (prevalensi 2,27% keseluruhan dan 2,24% pada uji), sementara jam tanpa pembacaan dipisahkan pada layanan API sebagai kelas alarm **`OUTAGE`**.

Analisis eksplorasi lanjutan (`python -m src.data.eda`, `results/metrics/eda_summary.json`) memperkuat dasar empiris rekayasa fitur:
- **Heterogenitas skala & skewness:** median konsumsi antargedung membentang dari 0,16 kWh hingga 4.130,83 kWh dengan skewness mentah **9,15**, yang turun menjadi **-0,472** sesudah transformasi `log1p`, membenarkan pemakaian fitur log dan rasio bebas skala.
- **Morfologi anomali:** terhadap acuan 24 jam sebelumnya, **47,10%** jam anomali berupa penurunan mendekati nol (`<= 1 kWh`), **45,11%** pergeseran moderat (`|z| <= 2`), **4,38%** lonjakan tajam (`> +2 SD`), dan **3,41%** penurunan tajam (`< -2 SD`). Temuan ini menjelaskan mengapa aturan *rolling z-score* tunggal gagal dan mengapa fitur *dynamics* + magnitudo absolut mendominasi.
- **Asosiasi dropout dengan anomali:** jam teramati yang didahului pembacaan hilang dalam 24 jam terakhir memiliki laju anomali **19,79%** dibanding **1,54%** tanpa dropout (**Odds Ratio = 15,78**, $\chi^2 = 94.889$, $p < 10^{-300}$), memvalidasi secara statistik peran fitur `f_missing_24h` dan `f_hours_since_valid`.

---

## 3. Arsitektur Pipeline dan Rekayasa Fitur Kausal

Keseluruhan eksperimen dan layanan dikendalikan oleh pipeline deterministik 22 tahap pada `scripts/run_all.py` (visualisasi arsitektur tersedia di `results/figures/pipeline_architecture.png`).

### 3.1 Kontrak Fitur Kausal

Setiap fitur pada waktu $t$ hanya boleh dihitung dari pembacaan aset yang sama pada waktu $\le t$:
- Setiap gedung direindeks ke grid waktu per jam penuh sebelum perhitungan jendela bergerak agar jendela 24 jam selalu mewakili 24 jam kalender.
- Semua statistik acuan (rata-rata, simpangan baku, median, minimum, maksimum pada jendela 6, 24, 168, dan 720 jam) dihitung pada deret yang digeser mundur satu langkah (`series.shift(1)`) agar titik saat ini tidak masuk ke acuannya sendiri.
- Fitur lintas gedung (`f_peer_dev`) sempat diuji lalu dihapus karena tidak dapat direproduksi pada inferensi satu aset dan memicu selisih skor hingga 57%.
- Kepatuhan kontrak diuji otomatis melalui `tests/test_features_no_leakage.py` (uji pemotongan riwayat pada titik $T$ mewajibkan nilai fitur untuk semua $t \le T$ identik bit-per-bit).

### 3.2 Ringkasan 34 Fitur Model

| Keluarga Fitur | Contoh Fitur | Jumlah |
|---|---|---|
| Tingkat pembacaan (*level*) | `f_log_value`, `f_ratio_med_{6,24,168,720}` | 5 |
| Deviasi (*deviation*) | `f_z_{6,24,168,720}`, `f_dev_rel_{6,24,168,720}` | 8 |
| Dinamika (*dynamics*) | `f_diff1`, `f_abs_diff1`, `f_diff1_z24`, `f_delta_{24,168}`, `f_ratio_{24,168}`, momentum | 9 |
| Volatilitas (*volatility*) | `f_cv_{24,168}`, `f_range_{24,168}` | 4 |
| Ketersediaan (*availability*) | `f_missing_24h`, `f_hours_since_valid` | 2 |
| Kalender (*calendar*) | sinus/kosinus jam dan hari, bulan, akhir pekan | 6 |
| **Total** | | **34** |

---

## 4. Hasil Pemodelan dan Evaluasi

### 4.1 Perbandingan Tujuh Model pada Validasi

Seluruh model dievaluasi pada 30 gedung validasi (250.019 baris teramati) dengan ambang masing-masing dipilih melalui maksimasi $F_2$ (`results/tables/extended_baselines_val.csv`):

| Model | ROC-AUC | PR-AUC | Brier | Recall @ FPR 1% | Event Recall |
|---|---|---|---|---|---|
| Prior (konstan) | 0,5000 | 0,0215 | 0,02104 | 0,0100 | - |
| Rolling z-score (24 jam, tanpa label) | 0,5278 | 0,0547 | 0,08402 | 0,0670 | 0,6471 |
| Isolation Forest (tanpa label) | 0,8058 | 0,2296 | 0,13484 | 0,3006 | 0,4740 |
| Regresi logistik | 0,8087 | 0,5715 | 0,01304 | 0,5651 | 0,7803 |
| Random Forest | 0,9345 | 0,7946 | 0,00772 | 0,7773 | 0,8910 |
| HistGBDT | 0,9502 | 0,8128 | 0,00654 | 0,7909 | 0,8979 |
| **XGBoost tuned (terpilih)** | **0,9562** | **0,8198** | **0,00662** | **0,7989** | **0,8962** |

Pencarian hiperparameter menggunakan grid deterministik 6 kandidat (`results/metrics/tuning_best.json`). Seluruh kandidat berada dalam selisih 0,0026 PR-AUC, menunjukkan permukaan hiperparameter datar sehingga kualitas fitur dan pelabelan jauh lebih menentukan daripada penyetelan halus parameter.

### 4.2 Evaluasi Holdout Tunggal dan Validasi Silang 5-Lipatan

Model terpilih (`models/xgb_final.json`, 734 pohon efektif) dan ambang validasi (`0,128280`) dibekukan sebelum menyentuh 30 gedung uji (`results/metrics/holdout_test_final.json`):

| Metrik Evaluasi | Holdout 30 Gedung | 5-Fold Outer CV (200 Gedung) |
|---|---|---|
| ROC-AUC | 0,9524 (CI 95%: 0,9249-0,9702) | 0,9427 +/- 0,0080 [0,9349-0,9537] |
| PR-AUC | 0,8342 | 0,7673 +/- 0,0203 [0,7431-0,7886] |
| Skor Brier | 0,00613 | 0,0093 +/- 0,0012 |
| ECE (12 kelompok kuantil) | 0,0005 | - |
| Recall @ FPR 1% | 0,8089 | 0,7443 +/- 0,0386 |
| Event Recall | 0,8228 (441/536) | 0,8660 +/- 0,0459 |
| Median Recall per Gedung | 0,842 | 0,8543 +/- 0,0257 |
| Median Latensi / Alarm Palsu | 1 jam / 0,056 per gedung-hari | - |

Pelaporan kedua protokol secara berdampingan memperlihatkan bahwa PR-AUC pada holdout tunggal berada di bagian atas sebaran populasi 200 gedung, sementara ROC-AUC dan recall episode tetap tinggi dan konsisten di seluruh lipatan.

### 4.3 Ablasi Fitur, Pembobotan Kelas, dan Interpretasi SHAP

1. **Ablasi per keluarga fitur (`results/tables/ablation_families_only.csv`):** keluarga *dynamics* sendiri mencapai ROC-AUC 0,9284, PR-AUC 0,7657, dan recall episode 0,8806. Keluarga *deviation* mencapai 0,9072/0,7268, *level* 0,9011/0,6734, *volatility* 0,8290/0,4507, *availability* 0,6492/0,0870, dan *calendar* 0,7290/0,0640.
2. **Pembobotan kelas:** penambahan `scale_pos_weight = 42,4` menaikkan recall episode validasi dari 0,8962 ke 0,9118 (+1,6 poin), tetapi merusak kalibrasi probabilitas (Brier memburuk dari 0,00662 menjadi 0,02338). Varian tanpa pembobotan dipertahankan agar probabilitas tetap terkalibrasi.
3. **Heterogenitas per gedung (`results/tables/holdout_per_building_final.csv`):** 8 dari 30 gedung mencapai recall di atas 0,90, tetapi 4 gedung di bawah 0,50 (terendah gedung 32 dengan recall 0,017) karena anomali pada gedung tersebut berukuran kecil dibanding volatilitas normalnya sendiri.
4. **SHAP dan ablasi 29 fitur bebas skala (`results/metrics/shap_summary_final.json`, `scale_free_ablation.json`):** dua kontributor terbesar menurut TreeSHAP adalah `f_log_value` (0,567) dan `f_abs_diff1` (0,554). Penghapusan 5 fitur berskala absolut menghasilkan varian 29 fitur yang mempertahankan ROC-AUC uji (0,9523) dengan penurunan PR-AUC menjadi 0,8151, sekaligus meningkatkan transfer lintas domain pada simulasi panas bumi.

---

## 5. Uji Transfer pada Simulasi Peralatan Bantu Panas Bumi (`SIMULATED`)

Empat sinyal sintetis per jam selama 90 hari (2.160 jam per sinyal; total 252 jam gangguan berlabel) dibangkitkan oleh `src/simulation/geothermal.py`: daya pompa pendingin (kavitasi 36 jam), arus kompresor NCG (pengotoran 120 jam), temperatur bantalan turbin (overheat 72 jam), dan level separator (drift 24 jam). Data ini sepenuhnya **SIMULASI**, bukan pengukuran PLTP Kamojang.

| Peralatan (Gangguan) | ROC-AUC (34f) | PR-AUC (34f) | Ambang Beku (34f) | Kalibrasi Kuantil 2% (34f) | Kalibrasi Kuantil 2% (29f Bebas Skala) |
|---|---|---|---|---|---|
| Bantalan (overheat) | 0,5790 | 0,0943 | 0 / 72 | 9 / 72 | 14 / 72 |
| Kompresor (pengotoran) | 0,3892 | 0,0416 | 0 / 120 | 1 / 120 | 1 / 120 |
| Pompa (kavitasi) | 0,8678 | 0,1415 | 0 / 36 | 13 / 36 | 14 / 36 |
| Separator (level drift) | 0,9536 | 0,1101 | 0 / 24 | 11 / 24 | 19 / 24 |
| **Total / Rata-rata** | **0,6974** | **0,0969** | **0 / 252** | **34 / 252** | **48 / 252** |

Kesimpulan uji transfer:
- Ambang probabilitas yang dikalibrasi pada gedung (`0,1283`) tidak dapat ditransfer begitu saja ke peralatan lain karena skala skor domain baru jauh lebih rendah.
- Kalibrasi kuantil per aset tanpa label (persentil ke-98 dari 14 hari normal pertama masing-masing seri) memulihkan deteksi pada aset yang kualitas pemeringkatannya baik (separator mencapai recall 79,2% pada FPR 2,8%), dan varian 29 fitur bebas skala menaikkan rata-rata ROC-AUC transfer dari 0,6974 menjadi 0,7105.
- Gangguan lambat seperti pengotoran kompresor tetap gagal terdeteksi oleh model listrik gedung, menunjukkan perlunya pelatihan ulang berbasis data SCADA multivariat untuk penerapan lapangan nyata.

---

## 6. Implementasi Sistem AIoT v1.1

Layanan lokal dibangun di atas FastAPI (`backend/app/main.py`) dan antarmuka web 7 tampilan (`backend/app/static/index.html`) dengan komponen utama:
1. **Konsistensi Training-Serving:** seluruh endpoint (`/score`, `/batch`, `/live/{id}`, `/datasets/{id}/score`, `/simulate`) memakai `build_feature_frame` yang sama dengan pelatihan, diuji hingga toleransi $10^{-6}$ (`tests/test_inference.py`).
2. **Persistensi SQLite WAL (`backend/app/storage.py`):** menyimpan buffer pembacaan live (hingga 2.200 jam/aset), ambang kustom per aset, serta riwayat alarm agar bertahan saat server dimulai ulang.
3. **Cached Scoring (`backend/app/live.py`):** menghindari komputasi ulang fitur dan inferensi ketika dashboard melakukan polling tanpa ada pembacaan baru atau perubahan ambang.
4. **Kalibrasi Per Aset (`src/inference/calibration.py`):** menyediakan kalibrasi kuantil tanpa label maupun $F_\beta$ berlabel melalui `/assets/{building_id}/calibrate`.
5. **Pemantauan Drift Online (`src/monitoring/drift.py`):** menghitung Population Stability Index (PSI) dan uji Kolmogorov-Smirnov dua sampel pada pembacaan dan skor model melalui `GET /live/{building_id}/drift`.
6. **Manajemen Alarm & Keamanan:** pelacakan status alarm `OPEN -> ACKNOWLEDGED -> RESOLVED` (`/alerts`), konektor REST eksternal dengan perlindungan SSRF (`/connection/*`), serta autentikasi `AIOT_API_KEY` opsional.

---

## 7. Verifikasi dan Reprodusibilitas

- **Pipeline otomatis:** `python scripts/run_all.py` (22 tahap) dan `python scripts/build_paper.py` (membangun ketiga PDF naskah).
- **Pengujian otomatis:** **80 tes pytest lulus** mencakup uji kebocoran fitur, konsistensi inferensi, metrik, kontrak API (`/health`, `/model`, `/score`, `/batch`, `/datasets/*`, `/live/*`, `/connection/*`, `/assets/*`, `/alerts`), guard anti-stride & anti-OOM span, kalibrasi & drift, simulasi, dan kesesuaian angka pada tiga naskah LaTeX.
- **Uji antarmuka & layanan langsung:** `node tests/dashboard-smoke.cjs` (OK), `scripts/setup_web.ps1 -Check` (PASSED), dan `scripts/smoke_web.ps1` (9/9 PASS).

---

## 8. Batasan dan Arah Pengembangan

1. Belum tersedia akses split kompetisi Kaggle LEAD maupun data SCADA aktual PLTP Kamojang.
2. Pemodelan saat ini bersifat univariat per jam dan memerlukan riwayat awal minimal 168 jam agar fitur jendela panjang stabil.
3. Untuk implementasi lapangan skala industri, sistem perlu dilengkapi adapter protokol OT (MQTT/OPC-UA), migrasi basis data ke TimescaleDB, autentikasi pengguna berbasis peran, serta pelatihan ulang pada data multivariat dari peralatan target (dirinci pada `docs/UPGRADE_DESIGN.md`).
