# Tahap Perancangan Upgrade: AIoT Energy Anomaly Detection

Dokumen ini merinci rencana pengembangan proyek **AIoT-LEAD** untuk tiga konteks penggunaan (riset lab/skripsi, publikasi jurnal atau konferensi, serta penerapan AIoT lokal hingga lapangan) tanpa mengganggu model dan artefak evaluasi yang sudah dibekukan.

---

## 1. Peta Arsitektur Target

```mermaid
flowchart LR
    subgraph C1["Tahap 1: Riset Lab & Skripsi"]
        A1["LEAD1.0-small Audit & EDA"] --> A2["34 Fitur Kausal + Uji Truncasi"]
        A2 --> A3["Building-Disjoint 140/30/30 + XGBoost"]
        A3 --> A4["SHAP + CRISP-DM + 79 Tes Otomatis"]
    end

    subgraph C2["Tahap 2: Publikasi Jurnal / Konferensi"]
        B1["Extended Baselines: Z-Score, RF, HistGBDT"]
        B2["Ablasi Bebas Skala (29 fitur)"]
        B3["5-Fold Outer Building-Disjoint CV"]
        B4["18 Sitasi Terverifikasi + 3 PDF IEEEtran"]
    end

    subgraph C3["Tahap 3: AIoT Produksi / Lapangan"]
        D1["Ingest: REST + Adapter MQTT / OPC-UA"]
        D2["Storage: SQLite WAL -> TimescaleDB"]
        D3["Inference: Cached Scoring + Ambang Per Aset"]
        D4["Ops: Drift PSI/KS + Siklus Alarm + Auth"]
    end

    C1 --> C2
    C1 --> C3
    B2 -. "Bukti kalibrasi per aset" .-> D3
```

---

## 2. Matriks Kelemahan, Solusi, dan Status

| Konteks | Celah yang Ditemukan | Solusi & Modul | Status |
|---|---|---|---|
| Riset / Lab | Kegagalan encoding UTF-8 Windows di `run_all.py`, celah tes `/datasets` & `/live`, bug `duplicates_removed` & ID non-numerik | Perbaikan UTF-8, validasi ketat di `datasets.py`/`live.py`/`main.py`, tambahan tes API & simulasi | Selesai |
| Publikasi | Pembanding awal terlalu sedikit | `src/models/extended_baselines.py` (Rolling Z-Score, RandomForest, HistGBDT) | Selesai & dijalankan |
| Publikasi | Fitur teratas SHAP masih memuat skala absolut | `src/models/scale_free_study.py` (ablasi 29 fitur bebas skala + uji transfer) | Selesai & dijalankan |
| Publikasi | Evaluasi hanya pada 1 split (30 gedung) | `src/evaluation/multisplit.py` (5-fold outer CV pada 200 gedung) | Selesai & dijalankan |
| Publikasi | Referensi pustaka tipis & identitas penulis kosong | 18 sitasi terverifikasi ditambahkan ke naskah; kolom `\author{}` siap diisi nama penulis | Siap isi nama penulis |
| AIoT Lokal | Buffer `/live` hilang saat restart & skor dihitung ulang tiap poll | `backend/app/storage.py` (SQLite WAL) + cached scoring di `backend/app/live.py` | Selesai & diuji |
| AIoT Lokal | Ambang global (`0,1283`) tidak cocok untuk semua aset | `src/inference/calibration.py` + endpoint `/assets/{id}/threshold` & `/calibrate` | Selesai & diuji |
| AIoT Lokal | Belum ada pemantauan pergeseran data | `src/monitoring/drift.py` (PSI & KS test) + `GET /live/{id}/drift` | Selesai & diuji |
| AIoT Lokal | Belum ada alur tindak lanjut alarm & auth | Tabel `alerts` di `backend/app/storage.py` (`/alerts`, `ack`/`resolve`) + middleware `AIOT_API_KEY` | Selesai & diuji |
| AIoT Lapangan | Protokol OT (MQTT/OPC-UA), TimescaleDB, data SCADA PLTP nyata | Rancangan migrasi lapangan (Bagian 4, menunggu infrastruktur dan data B-002) | Dirancang |

---

## 3. Rincian Peningkatan Tahap 2 (Publikasi Ilmiah)

1. **Perluasan Baseline (`src/models/extended_baselines.py`)**: menambahkan `rolling_zscore` (tanpa label, `|f_z_24|`), `random_forest`, dan `hist_gbdt` (GBDT berbasis histogram dengan dukungan `NaN` natif) pada 30 gedung validasi yang identik.
2. **Studi Bebas Skala (`src/models/scale_free_study.py`)**: membandingkan model penuh 34 fitur terhadap varian 29 fitur bebas skala (tanpa `f_log_value`, `f_diff1`, `f_abs_diff1`, `f_delta_24`, `f_delta_168`) pada holdout gedung dan uji transfer simulasi panas bumi dengan kalibrasi kuantil 2% tanpa label.
3. **Validasi Silang Luar 5-Lipatan (`src/evaluation/multisplit.py`)**: membagi seluruh 200 gedung menjadi 5 fold uji tak terlihat (40 gedung/fold) dengan pemisahan internal 130/30 latih/validasi, melaporkan rata-rata dan simpangan baku di seluruh populasi gedung.
4. **Diagram Pipeline Otomatis (`src/evaluation/pipeline_diagram.py`)**: membangkitkan grafik 300 DPI (`results/figures/pipeline_architecture.png`) langsung dari metrik JSON untuk disisipkan ke ketiga naskah PDF.

---

## 4. Rancangan Tahap 3 (AIoT Lokal v1.1 dan Migrasi Lapangan)

### 4.1 Komponen v1.1 yang Sudah Berjalan Lokal

- **Persistensi & Cache:** `backend/app/storage.py` (SQLite WAL di `data/live/aiot_runtime.db`) menyimpan pembacaan live, override ambang per aset, dan alarm terdeduplikasi. `LiveHub.scored_frame()` menyimpan cache skor berdasarkan `(updated_at, threshold)`.
- **Endpoint Operasional:**
  - `GET /assets/thresholds`, `GET/PUT/DELETE /assets/{building_id}/threshold`, `POST /assets/{building_id}/calibrate`
  - `GET /live/{building_id}/drift`
  - `GET /alerts`, `POST /alerts/{alert_id}/ack`, `POST /alerts/{alert_id}/resolve`
- **Keamanan Opsional:** variabel lingkungan `AIOT_API_KEY` mengaktifkan verifikasi `X-API-Key` atau `Authorization: Bearer` (dengan perbandingan waktu konstan) tanpa mengganggu penggunaan demo lokal saat tidak disetel.

### 4.2 Jalur Migrasi ke Pilot Lapangan (Tahap Lanjut)

Apabila infrastruktur lapangan dan ekspor SCADA asli (B-002) sudah tersedia:
1. **Ingest OT/Edge:** tambahkan adapter terpisah untuk MQTT atau OPC-UA yang mengagregasi telemetri sub-jam menjadi interval target lalu mengirim ke `POST /live/ingest` menggunakan `X-API-Key`.
2. **Database & Antrean:** ganti backend `RuntimeStore` dari SQLite WAL ke PostgreSQL/TimescaleDB (hypertable telemetri) dan pisahkan worker inferensi melalui Redis Streams/NATS bila jumlah aset melampaui ratusan unit.
3. **Model Multivariat:** perluas pembentuk fitur kausal dengan rasio dan residual lintas sensor (misalnya arus motor terhadap debit, temperatur bantalan terhadap beban turbin) dan latih ulang pada data berlabel dari pembangkit tujuan.
4. **Deployment Produksi:** kemas layanan dalam kontainer dengan reverse proxy TLS (Caddy/Nginx), autentikasi RBAC/OIDC untuk dashboard, serta ekspor metrik sistem.
