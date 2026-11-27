# Blockers and External Dependencies

Catatan ketergantungan eksternal yang berada di luar cakupan repositori ini. Setiap butir menjelaskan bagian yang tertahan, langkah alternatif yang sudah diterapkan, serta cara membukanya bila sumber daya tersedia.

---

## B-001: Akses dataset kompetisi Kaggle LEAD memerlukan kredensial

**Status:** Terbuka (tidak menghambat alur riset)  
**Dicatat:** 2026-11-09

**Kendala**  
Pembagian resmi kompetisi *Large-scale Energy Anomaly Detection* (LEAD) di Kaggle (`train.csv` 200 gedung, `test.csv` 206 gedung, `train_features.csv`, `test_features.csv`, `submission_format.csv`, sekitar 1,34 GB) memerlukan akun Kaggle terautentikasi yang sudah menyetujui aturan kompetisi. Tanpa kredensial tersebut, skor leaderboard kompetisi tidak dapat dibandingkan secara langsung.

**Langkah yang diambil**  
Sebagai gantinya, seluruh eksperimen memakai dataset nyata `lead1.0-small.csv` dari repositori publik penulis LEAD (`samy101/lead-dataset`), yang memuat skema identik dengan 200 gedung dan 1,75 juta pembacaan per jam beranotasi. Seluruh metrik dievaluasi pada pemisahan *building-disjoint* internal (140/30/30) dan validasi silang luar 5-lipatan.

**Cara membuka (opsional)**  
Simpan token API Kaggle di `~/.kaggle/kaggle.json`, setujui aturan kompetisi di Kaggle, lalu jalankan `python scripts/fetch_data.py --kaggle`.

---

## B-002: Belum tersedia data SCADA asli PLTP Kamojang

**Status:** Terbuka (sesuai desain; modul simulasi digunakan untuk uji jalur inferensi)  
**Dicatat:** 2026-11-09

**Kendala**  
Tidak ada ekspor data SCADA atau telemetri aktual dari PLTP Kamojang yang dapat dipakai secara publik. Karena itu, tidak ada klaim performa lapangan maupun prevalensi gangguan aktual pada pembangkit tersebut.

**Langkah yang diambil**  
Modul `src/simulation/geothermal.py` membangkitkan empat seri waktu sintetis untuk peralatan bantu panas bumi dengan parameter terdokumentasi dan jendela gangguan yang diketahui. Seluruh keluaran diberi tanda `SIMULATED` pada kode, nama file, grafik, payload API, serta naskah laporan.

**Cara membuka (opsional)**  
Sediakan ekspor SCADA teranonimisasi (`timestamp`, `tag`, `value`, `unit`, `equipment_id`) beserta izin tertulis penggunaannya.

---

## B-003: Distribusi LaTeX untuk kompilasi PDF naskah

**Status:** Selesai (2026-11-10)

TinyTeX telah terpasang di profil lokal (`%LOCALAPPDATA%\TinyTeX`) dan `scripts/build_paper.py` mendeteksi `pdflatex` secara otomatis untuk mengompilasi `paper/main.pdf`, `paper/indonesia/lead-gedung.pdf`, dan `paper/indonesia/simulasi-geothermal.pdf`.
