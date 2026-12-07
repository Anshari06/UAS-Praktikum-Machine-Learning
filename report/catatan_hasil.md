# Catatan Hasil Run — Kelompok 1, UAS ML Bagian II

File kerja untuk mencatat **apa yang benar-benar terjadi** di tiap run, sebagai bahan laporan. Bukan laporan itu sendiri.

> **§1 adalah salinan; sumber asli = `src/config.py`, `requirements.txt`, dan `artifacts/meta.json`.** Kalau ada perbedaan, sumber asli yang menang.

## 0. Cara pakai

1. **Angka disalin dari output/file asli**, bukan diketik dari ingatan dan bukan dikarang AI. Kalau meminta AI mengisi file ini, suruh ia **membaca `artifacts/results.csv` dan output notebook**, dan tempel sumbernya.
2. Tiap angka punya kolom **Sumber** (file/sel/perintah) dan **Status**:
   - ✓ = sudah dicek manusia terhadap output asli
   - ◐ = tercatat dari AI coder/run awal, **belum dicek ulang**
   - ☐ = belum ada
3. Hanya run berstatus **FINAL** yang boleh masuk laporan. Run debugging dan tuning dicatat, tapi tidak dipakai di tabel perbandingan.
4. Kalau ada rerun, jangan timpa diam-diam: tandai run lama "digantikan", update angka, catat alasannya di bagian 12.
5. Angka ditulis mentah seperti di CSV (titik desimal). Format koma desimal dilakukan saat masuk laporan.
6. Selisih antar skenario kurang dari 0,005 (AUC) tidak boleh diklaim sebagai perbedaan (satu seed, bisa noise).

---

## 1. Metadata dan konfigurasi terkunci

| Item | Nilai | Sumber | Status |
|---|---|---|---|
| Kelompok / anggota | Kelompok 1: Diaul Haq, Muhammad Anshari Shidqi, Putri Atika Mahardika Dewi | tabel Sheets | ✓ |
| Repo | https://github.com/Anshari06/UAS-Praktikum-Machine-Learning | remote origin | ✓ |
| Commit hash run FINAL | `987a962` (commit yang di-clone di Colab) | `git rev-parse --short HEAD` saat run | ✓ |
| Tanggal run FINAL | 2026-12-07 | log run | ✓ |
| Hardware run FINAL | Colab GPU (`/physical_device:GPU:0`), Linux 6.6.159, Python 3.13.16 — tipe GPU tidak dicatat di meta.json | `artifacts/meta.json` | ✓ |
| Versi library | python 3.13.16 / tensorflow 2.21.0 / scikit-learn 1.6.1 / imbalanced-learn 0.14.2 / pandas 2.2.3 / numpy 2.4.6 | `artifacts/meta.json`; `requirements.txt` sudah disamakan dengan ini | ✓ |
| Seed | 42 | `src/config.py` | ✓ |
| `duration` | dibuang di semua skenario | README #3 | ✓ |
| Split | 80/20, stratify; validation 10% dari train, diambil sebelum resampling | `src/config.py` | ✓ |
| PCA | `n_components=0.95`, fit train saja | `src/config.py` | ✓ |
| Threshold | 0,5 | `src/config.py` | ✓ |
| Hyperparameter terkunci (`PARAMS`) | lr 0,0005 / batch 32 / dropout 0,3 / epochs 50 / patience 7 | `src/config.py` + bagian 7 | ✓ |
| Early stopping | `monitor='val_auc'`, `mode='max'`, `restore_best_weights=True` | `src/run_scenarios.py` | ✓ |
| Aturan target akurasi > 85% | Cukup **minimal salah satu** dari 6 skenario (arahan dosen/asisten, disampaikan lisan — tidak ada screenshot) | kesepakatan kelas; §8.3 membuktikan S1/S2 = 89,20% | ✓ |

> Soal hanya menulis "Akurasi minimal > 85%" tanpa menjelaskan cakupannya. Kelompok memakai tafsir **cukup minimal satu skenario** (arahan dosen/asisten yang disampaikan lisan; tidak disimpan screenshot-nya). Kalau saat asistensi jawaban itu berbeda, angka S3–S6 tinggal dibaca ulang dari `results.csv` — tidak ada yang perlu dihitung ulang.
> Implikasi untuk analisis: S1/S2 diharapkan jadi penjamin target. S3–S6 boleh di bawah 85% akibat resampling, tapi angkanya dicatat dan dijelaskan, bukan diutak-atik dengan skor test.

---

## 2. Log run

| Run ID | Tanggal | Commit | Hardware | Skenario | Tujuan | Hasil singkat | Status |
|---|---|---|---|---|---|---|---|
| D1 | 2026-12-07 | `f4d1184` | venv lokal, CPU | smoke | uji jalur kode (data mini 240 baris) | tidak dipakai untuk angka laporan | dibuang |
| T1 | 2026-12-07 | `987a962` | Colab GPU | S1 (8 kombinasi) | tuning | terpilih lr 0,0005 / batch 32 / dropout 0,3, val_auc 0,8230 | tuning |
| **F1** | 2026-12-07 | `987a962` | Colab GPU (TF 2.21.0) | S1–S6 satu sesi | **final** | S1 akurasi 89,20%, AUC 0,7918; lihat §8 | **FINAL** |
| A1 | 2026-12-07 | setelah `987a962` | venv lokal, CPU (TF 2.17.0) | S1 tanpa vs dengan `duration` | ablation §9 | AUC 0,7917 vs 0,9225 | ablation, bukan F1 |

Aturan: **satu Run ID final** berisi S1–S6 dari satu sesi dan satu mesin. Kalau ada skenario yang diulang di sesi lain, waktu komputasinya tidak boleh dibandingkan dengan yang lain.

---

## 3. Dataset dan EDA

Sumber: notebook `01_eda.ipynb` (tugas T3) — **sudah dieksekusi in-place; output tersimpan di file notebook** dan bisa diverifikasi langsung dari repo.

| Item | Nilai | Sumber | Status |
|---|---|---|---|
| Ukuran | 45.211 baris × 17 kolom (16 fitur + target `y`) | `df.shape`, `01_eda.ipynb` §1 | ✓ |
| Distribusi target | no 39.922 / yes 5.289 (88,3% : 11,7%) | `df['y'].value_counts()`, `01_eda.ipynb` §1 | ✓ |
| `unknown` poutcome | 36.959 | `01_eda.ipynb` §3 | ✓ |
| `unknown` contact | 13.020 | `01_eda.ipynb` §3 | ✓ |
| `unknown` education | 1.857 | `01_eda.ipynb` §3 | ✓ |
| `unknown` job | 288 | `01_eda.ipynb` §3 | ✓ |
| NaN | 0 di semua kolom (`unknown` = kategori sendiri) | `load_data()`, `01_eda.ipynb` §1 | ✓ |
| `pdays = -1` | 36.954 baris (81,7%) = belum pernah dikontak | `01_eda.ipynb` §2 | ✓ |
| Korelasi dengan target | pdays 0,10; previous 0,09 | `01_eda.ipynb` §4 | ✓ |
| Statistik numerik (`describe`) | ada di output `01_eda.ipynb` §2 | EDA | ✓ |

Rujukan gambar: `report/figures/distribusi_kelas.png`, `unknown_per_kolom.png`, `korelasi_numerik.png`

---

## 4. Preprocessing

Sumber: `src/preprocess.py` (tugas T2).

| Item | Nilai | Sumber | Status |
|---|---|---|---|
| Fitur input (tanpa `duration`) | 15 | `config.py`, `X_train.shape` | ✓ |
| Fitur setelah encoding | 47 (6 numerik + 3 biner + 38 one-hot: job 12, marital 3, education 4, contact 3, month 12, poutcome 4) | `X_train.shape[1]`, tes `test_feature_count` | ✓ |
| Train / test | 36.168 / 9.043 | tes `test_split_sizes_and_stratify` | ✓ |
| Dari train: fit / val | 32.551 / 3.617 | `make_val_split`, `01_eda.ipynb` §5 | ✓ |
| Proporsi "yes" train / val / test | 11,6982% / 11,6948% / 11,6997% | `value_counts(normalize=True)` | ✓ |
| Bukti anti-bocor | scaler dan PCA fit di train saja; val diambil sebelum resampling | tes `test_scaler_fit_on_train_only`, `test_pca_fit_on_train_only`, `test_val_is_not_resampled` | ✓ |
| Hasil `pytest` | 25 passed, 0 skipped (termasuk `test_test_size_identical_across_scenarios`) | `pytest -q` | ✓ |

> Tes `test_test_size_identical_across_scenarios` sudah aktif setelah `artifacts/results.csv` ada dan lolos.

---

## 5. Ekstraksi fitur — PCA

| Item | Nilai | Sumber | Status |
|---|---|---|---|
| Fitur sebelum PCA | 47 | `scale_and_reduce` info | ✓ |
| Komponen untuk 95% variansi | 26 | `pca.n_components_`, `01_eda.ipynb` §6 | ✓ |
| Variansi kumulatif tepat | 0.9545 | `pca.explained_variance_ratio_.sum()` | ✓ |
| Waktu PCA (`pca_time_s`) | S2 0,0452 s / S5 0,0120 s / S6 0,0139 s | `results.csv` (Run F1) | ✓ |

Gambar: `report/figures/pca_explained_variance.png` (dengan garis 95%)

---

## 6. Penanganan imbalanced

| Skenario | Metode | n_fit sebelum | n_fit sesudah | Distribusi sesudah | Waktu (`resample_time_s`) | Status |
|---|---|---|---|---|---|---|
| S3 | SMOTE | 32.551 | 57.486 | 50:50 | 0,1237 | ✓ |
| S4 | RUS | 32.551 | 7.616 | 50:50 | 0,0117 | ✓ |
| S5 | SMOTE (setelah PCA) | 32.551 | 57.486 | 50:50 | 0,1364 | ✓ |
| S6 | RUS (setelah PCA) | 32.551 | 7.616 | 50:50 | 0,0111 | ✓ |

Catatan: val dan test **tidak** di-resample (cek `n_val` dan `n_test` di `results.csv`). Waktu resampling dari Run F1 (`results.csv`, Colab GPU); sebelumnya di venv lokal CPU 0,23 s (SMOTE) dan 0,01 s (RUS) — hanya sanity check.
PCA tidak mengubah jumlah baris, jadi S5 = S3 dan S6 = S4 dalam jumlah baris (sudah diverifikasi).

---

## 7. Arsitektur dan tuning

Arsitektur: Conv1D(64,3) → BN → MaxPool(2) → Conv1D(128,3) → BN → MaxPool(2) → Dropout → Flatten → Dense(64) → Dropout → Dense(1, sigmoid). Kode: `src/model.py` (tugas T4; tes `test_build_cnn_shapes` lolos).

Tuning di S1 saja, skor = `val_auc` terbaik (bukan skor test). Sumber: `artifacts/tuning.csv`.

| # | lr | batch | dropout | val_auc terbaik | epoch berjalan | Waktu (s) | Dipilih |
|---|---|---|---|---|---|---|---|
| 1 | 0,001 | 32 | 0,3 | 0,8158 | 20 | 93,75 | |
| 2 | 0,001 | 32 | 0,5 | 0,8113 | 31 | 124,90 | |
| 3 | 0,001 | 64 | 0,3 | 0,8168 | 24 | 67,29 | |
| 4 | 0,001 | 64 | 0,5 | 0,8068 | 21 | 53,65 | |
| 5 | 0,0005 | 32 | 0,3 | **0,8230** | 36 | 144,49 | **ya** |
| 6 | 0,0005 | 32 | 0,5 | 0,8137 | 27 | 119,29 | |
| 7 | 0,0005 | 64 | 0,3 | 0,8108 | 22 | 54,84 | |
| 8 | 0,0005 | 64 | 0,5 | 0,8208 | 47 | 109,37 | |

Terpilih: **lr 0,0005 / batch 32 / dropout 0,3** (val_auc 0,8230). Alasannya: val_auc tertinggi dari 8 kombinasi, unggul 0,0022 dari peringkat kedua (0,0005/64/0,5) dan 0,0072 dari kombinasi lr 0,001 terbaik. Selisih antar kombinasi kecil (0,8068–0,8230), jadi hyperparameter bukan faktor penentu utama — pemilihan tetap dikunci pada skor validasi agar skor test tidak bocor ke proses pemilihan.

---

## 8. Hasil S1–S6 (inti laporan)

> **Bagian ini di-generate oleh `scripts/catatan.py` dari `artifacts/results.csv`. Jangan diketik tangan.**

### 8.1 Tabel utama

| skenario | pca | resampling | n_fitur_in | n_fitur_out | n_fit | n_val | n_test | accuracy | precision | recall | f1 | auc | train_time_s | test_time_s | pca_time_s | resample_time_s | epochs_run |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| S1 | False | none | 47 | 47 | 32551 | 3617 | 9043 | 0.8920 | 0.6849 | 0.1418 | 0.2349 | 0.7918 | 151.5708 | 2.4975 | 0.0000 | 0.0000 | 34 |
| S2 | True | none | 47 | 26 | 32551 | 3617 | 9043 | 0.8920 | 0.6528 | 0.1635 | 0.2615 | 0.7845 | 93.0636 | 2.3003 | 0.0452 | 0.0000 | 20 |
| S3 | False | smote | 47 | 47 | 57486 | 3617 | 9043 | 0.8621 | 0.4197 | 0.4669 | 0.4421 | 0.7671 | 83.8566 | 1.3451 | 0.0000 | 0.1237 | 10 |
| S4 | False | rus | 47 | 47 | 7616 | 3617 | 9043 | 0.7845 | 0.3007 | 0.6352 | 0.4081 | 0.7817 | 36.1593 | 1.3464 | 0.0000 | 0.0117 | 21 |
| S5 | True | smote | 47 | 26 | 57486 | 3617 | 9043 | 0.8347 | 0.3560 | 0.5104 | 0.4194 | 0.7611 | 65.3472 | 0.8310 | 0.0120 | 0.1364 | 8 |
| S6 | True | rus | 47 | 26 | 7616 | 3617 | 9043 | 0.7985 | 0.3131 | 0.6049 | 0.4126 | 0.7752 | 27.0950 | 0.8280 | 0.0139 | 0.0111 | 18 |

### 8.2 Selisih terhadap S1

| skenario | dauc | drecall | daccuracy | dtrain_time_s | dtest_time_s |
|---|---|---|---|---|---|
| S1 | 0.0000 | 0.0000 | 0.0000 | 0.0000 | 0.0000 |
| S2 | -0.0072 | 0.0217 | 0.0000 | -58.5073 | -0.1972 |
| S3 | -0.0247 | 0.3251 | -0.0299 | -67.7142 | -1.1525 |
| S4 | -0.0101 | 0.4934 | -0.1075 | -115.4115 | -1.1511 |
| S5 | -0.0307 | 0.3686 | -0.0573 | -86.2236 | -1.6665 |
| S6 | -0.0165 | 0.4631 | -0.0934 | -124.4759 | -1.6696 |

### 8.3 Pemeriksaan keabsahan hasil (isi setelah F1)

| Cek | Hasil | Status |
|---|---|---|
| `n_test` identik di S1–S6 | 9.043 di keenam skenario | ✓ |
| `n_val` kurang lebih sama di S1–S6 | 3.617 di keenam skenario (identik) | ✓ |
| `n_fit` naik di S3/S5 dan turun di S4/S6 dibanding S1 | naik 32.551 → 57.486 (S3/S5); turun → 7.616 (S4/S6) | ✓ |
| Semua skenario dari satu Run ID dan satu hardware | Run F1, satu sesi Colab GPU (TF 2.21.0) | ✓ |
| Ada skenario dengan akurasi > 85% (target: minimal satu) | S1 dan S2 = 89,20% | ✓ |
| `epochs_run` masuk akal (tidak selalu 50, tidak selalu 1) | 8–34 epoch (early stopping aktif di semua run) | ✓ |

### 8.4 Observasi per skenario (tulis apa yang terlihat, bukan interpretasi)

| Skenario | Observasi (merujuk angka/kurva) | Anomali? |
|---|---|---|
| S1 | Akurasi 0,8920; AUC 0,7918; recall 0,1418; 34 epoch; train terpanjang (151,57 s) karena 34 epoch penuh. Baseline "selalu no" = 0,8830 → selisih akurasi hanya +0,0090. | Tidak. Recall rendah konsisten dengan threshold 0,5 pada data timpang. |
| S2 | Akurasi identik dengan S1 (0,8920) tetapi AUC lebih rendah (0,7845) dan recall lebih tinggi (0,1635); 26 fitur, train 93,06 s (20 epoch). | Akurasi sama persis meskipun prediksi per baris berbeda (presisi/recall beda) — kebetulan jumlah benar sama, bukan duplikasi. |
| S3 | Recall naik ke 0,4669 tetapi akurasi turun ke 0,8621 dan presisi 0,4197; AUC 0,7671; 10 epoch. | Tidak. Kurva validasi berhenti cepat (epoch 10). |
| S4 | Recall tertinggi 0,6352, akurasi terendah 0,7845, AUC 0,7817; train tercepat 36,16 s (7.616 baris). | Tidak. |
| S5 | Recall 0,5104, akurasi 0,8347, AUC 0,7611 (terendah); 8 epoch. | Tidak. |
| S6 | Recall 0,6049, akurasi 0,7985, AUC 0,7752; train tercepat kedua 27,10 s. | Tidak. |

---

## 9. Ablation `duration` (dengan vs tanpa)

Pipeline sama (S1), hanya `duration` yang berbeda. **Tidak masuk `results.csv`.** Dijalankan di venv lokal CPU (TF 2.17.0), kode `scripts/ablation_duration.py`, output `artifacts/ablation_duration.csv`.

| Konfigurasi | Akurasi | Presisi | Recall | AUC | Fitur masuk | Sumber | Status |
|---|---|---|---|---|---|---|---|
| Tanpa `duration` (dipakai) | 0,8931 | 0,6798 | 0,1626 | 0,7917 | 47 | `ablation_duration.csv` | ✓ |
| Dengan `duration` | 0,9028 | 0,6630 | 0,3440 | 0,9225 | 48 | `ablation_duration.csv` | ✓ |

Kesimpulan (hanya dari angka di atas): dengan `duration`, AUC melompat 0,7917 → 0,9225 (+0,1308) dan recall 0,1626 → 0,3440, sedangkan akurasi hanya naik 0,0097. Artinya `duration` membawa informasi yang sangat kuat tentang hasil telepon — persis kebocoran yang membuat model tak bisa dipakai sebelum menelepon.
Alasan tetap dibuang: tidak tersedia saat prediksi (durasi baru diketahui setelah telepon selesai).

> Catatan kejujuran: model hasil ablation ini dijalankan dengan TF 2.17 di CPU, bukan env F1. Angka S1 "tanpa duration" di sini (0,8931 / 0,7917) hampir sama dengan S1 Run F1 (0,8920 / 0,7918) — perbedaan kecil karena urutan epoch/keras version, bukan karena data. Yang dibandingkan adalah pasangan di dalam tabel ini, jadi kedua baris memakai env yang sama.

---

## 10. Model terbaik dan UI

Aturan (README #12): AUC tertinggi → selisih < 0,005 pilih recall kelas "yes" lebih tinggi → masih seri pilih `test_time_s` lebih kecil.

> Tabel peringkat di-generate oleh `scripts/catatan.py` setelah F1.

| Peringkat | Skenario | AUC | Recall | test_time_s | Selisih AUC ke peringkat 1 |
|---|---|---|---|---|---|
| 1 | S1 | 0,7918 | 0,1418 | 2,4975 | 0 |
| 2 | S2 | 0,7845 | 0,1635 | 2,3003 | 0,0072 |
| 3 | S4 | 0,7817 | 0,6352 | 1,3464 | 0,0101 |
| 4 | S6 | 0,7752 | 0,6049 | 0,8280 | 0,0165 |
| 5 | S3 | 0,7671 | 0,4669 | 1,3451 | 0,0247 |
| 6 | S5 | 0,7611 | 0,5104 | 0,8310 | 0,0307 |

Terpilih: **S1**. AUC tertinggi (0,7918), selisih 0,0072 ke peringkat kedua (S2) sudah di atas ambang 0,005 sehingga tie-break recall tidak dipakai — walaupun S2 punya recall lebih tinggi, keunggulannya tidak cukup untuk menggantikan AUC. S1 juga memenuhi target akurasi > 85% (89,20%) dengan train time 151,57 s, dan tanpa PCA maupun resampling sehingga jalur inferensi UI paling sederhana. Catatan penting: recall S1 hanya 0,1418, jadi model ini lebih tepat dipakai sebagai penyaring risiko (AUC), bukan penentu tunggal siapa yang dihubungi.

Alasan yang sama ditulis di `artifacts/meta.json` (`best_reason`).

Uji UI dengan 5 input (dijalankan lewat `src/predict.py`, model `artifacts/S1/`):

| # | Input (ringkas) | Label asli | Probabilitas "yes" | Prediksi | Masuk akal? |
|---|---|---|---|---|---|
| 1 | age 64, balance 109, month jun (baris test) | yes | 0,7276 | yes | Ya — satu-satunya kelas yes yang tertangkap |
| 2 | age 31, balance 6.281, month oct (baris test) | yes | 0,3826 | no | Wajar — di bawah threshold 0,5, konsisten dengan recall rendah |
| 3 | age 40, balance 640, month may (baris test) | no | 0,0241 | no | Ya |
| 4 | age 44, balance 378, month may (baris test) | no | 0,0567 | no | Ya |
| 5 | ekstrem: age 95, balance −8.019, campaign 63, pdays −1, previous 0 | - | 0,0533 | no | Ya — fitur ekstrem tidak memicu probabilitas tinggi |

Baris uji disimpan di `artifacts/ui_test_rows.json` (bisa dipakai ulang untuk demo).

> **Patokan uji UI** (field lain tetap bawaan; diverifikasi terhadap `artifacts/S1/`):
>
> | # | Yang diubah | Probabilitas "yes" | Label |
> |---|---|---|---|
> | 1 | tidak ada (semua bawaan) | 0,2164 | NO |
> | 2 | age 65, job `retired`, balance 3000, month `sep`, poutcome `success` | 0,6844 | YES |
> | 3 | age 95, balance −8019, campaign 63, pdays −1, previous 0 | 0,2223 | NO |
>
> Tabel yang sama ada di `README.md` §7 dan dikunci di `tests/test_app.py`. Yang wajib sama adalah label; probabilitas boleh bergeser 3–4 desimal antar versi library.

- [ ] Diuji dari `git clone` bersih di laptop yang berbeda dari yang membuat UI (nama: ........ , tanggal: ........) — **belum**, menunggu uji rekan kelompok
- Screenshot: `report/figures/ui_*.png` — **belum** (ambil saat uji di laptop lain)

---

## 11. Bahan analisis (10 poin wajib)

Isi **setelah** F1 selesai. Kolom "Kesimpulan" hanya boleh terisi kalau didukung angka. Kalau selisih < 0,005 (AUC), tulis "tidak berbeda bermakna".

| # | Pertanyaan | Angka yang dibandingkan (tabel/sel) | Pola yang teramati | Kesimpulan | Kehati-hatian |
|---|---|---|---|---|---|
| 1 | Jebakan akurasi: akurasi S1 vs baseline "selalu no" (88,3%) | | | | |
| 2 | SMOTE vs RUS: recall, AUC vs akurasi (S1, S3, S4) | | | | |
| 3 | Pengaruh PCA (S1 vs S2): fitur, waktu, skor | | | | |
| 4 | PCA + resampling (S3/S4 vs S5/S6): sinergi atau mengganggu | | | | |
| 5 | PCA merugikan Conv1D? (S2/S5/S6) | | | | Ini dugaan; tulis "tidak terbukti" kalau angka tidak mendukung |
| 6 | Efisiensi waktu: train/test per skenario | | | | Hanya valid kalau satu sesi |
| 7 | Keterbatasan SMOTE di one-hot (S3) | | | | Argumen konseptual, bukan hasil ukur |
| 8 | Dampak `duration` (bagian 9) | | | | |
| 9 | CNN di data tabular vs model berbasis pohon | | | | Konseptual; kita tidak menjalankan model pohon |
| 10 | Pemilihan model terbaik (bagian 10) | | | | |

---

## 12. Jurnal keputusan dan masalah

Catat semua hal yang mengubah hasil atau cara kerja (bug ditemukan, rerun, perubahan konfigurasi, jawaban dosen). Ini bahan bab keterbatasan dan bukti proses.

| Tanggal | Run ID | Yang terjadi | Keputusan | Dampak ke laporan |
|---|---|---|---|---|
| 2026-12-06 | — | PJMK menjawab: target akurasi > 85% cukup **minimal salah satu** dari 6 skenario | S1/S2 dijadikan penjamin target; S3–S6 boleh di bawah dengan penjelasan trade-off | Analisis poin 1, cek §8.3 |
| 2026-12-06 | — | Keputusan `duration` dibuang berbasis prinsip (tidak tersedia saat prediksi), bukan ambang metrik | Ablation (§9) tetap dijalankan sebagai bukti seberapa besar dampaknya | Bab 3 laporan, poin analisis 8 |
| 2026-12-07 | — | Bug potensial ditemukan di awal: `validation_split` Keras mengambil ujung array yang berisi data sintetis SMOTE | Validasi dipisah dari train **sebelum** resampling dan dikirim lewat `validation_data` | §8.3 (n_val distribusi asli) |
| 2026-12-07 | F1 | `artifacts.zip` dari Colab terekstrak ganda (`artifacts/artifacts/`), sehingga `artifacts/results.csv` belum ada di posisi yang dibaca kode dan tes | Isi dipindah ke `artifacts/`, folder nested dihapus, `columns.json` (47 fitur) dicek ulang | Tanpa ini, tes `n_test` tetap skip dan laporan memakai angka dari tempat salah |
| 2026-12-07 | — | `requirements.txt` mem-pin TF 2.17.0, padahal Run F1 memakai TF 2.21.0 bawaan Colab (install pin tidak terpakai) | `requirements.txt` disamakan dengan env F1 sesuai `meta.json`; venv lokal dev tetap TF 2.17 dan semua tes lolos di dua versi | §1 tidak lagi mengklaim versi yang salah |
| 2026-12-07 | — | `model.keras` buatan Keras 3.6+ memuat field `quantization_config`; Keras 3.5 (TF 2.17) menolak memuatnya | `scripts/patch_keras_compat.py` menghapus field itu (bobot tidak berubah) | Model bisa dimuat TF 2.17 maupun 2.21, UI bisa didemokan di laptop mana pun |
| 2026-12-07 | A1 | Ablation `duration` dijalankan di CPU lokal (TF 2.17), terpisah dari F1 | Hasil dipakai sebagai bukti §9 saja; waktu komputasinya tidak dibandingkan | Poin analisis 8, bab keterbatasan |

---

## 13. Daftar gambar

| File | Isi | Bab laporan | Dibuat di | Ada? |
|---|---|---|---|---|
| `distribusi_kelas.png` | Distribusi kelas target | 2 | `01_eda.ipynb` §1 | ✓ |
| `unknown_per_kolom.png` | Jumlah `unknown` per kolom | 2 | `01_eda.ipynb` §3 | ✓ |
| `korelasi_numerik.png` | Korelasi fitur numerik + target | 2 | `01_eda.ipynb` §4 | ✓ |
| `pca_explained_variance.png` | Explained variance + garis 95% | 4 | `01_eda.ipynb` §6 | ✓ |
| `class_dist_before_after.png` | Distribusi kelas sebelum/sesudah resampling | 5 | `scripts/figures.py` | ✓ |
| `arsitektur.png` | Diagram 1D-CNN | 6 | `scripts/figures.py` | ✓ |
| `curve_S1.png` ... `curve_S6.png` | Kurva loss/AUC train vs val | 7 | `scripts/figures.py` | ✓ |
| `roc_all.png` | ROC S1–S6 dalam satu grafik | 7 | `scripts/figures.py` | ✓ |
| `cm_best.png` | Confusion matrix model terbaik (S1) | 7 | T7 → disalin `scripts/figures.py` | ✓ |
| `bar_metrics.png` | Recall dan AUC antar skenario | 8 | `scripts/figures.py` | ✓ |
| `bar_time.png` | Waktu training dan testing antar skenario | 8 | `scripts/figures.py` | ✓ |
| `ui_*.png` | Screenshot UI | 9 | T9 (uji di laptop lain) | ☐ |

---

## 14. Cek akhir sebelum angka dipindah ke laporan

- [x] Semua angka berstatus ✓ (kecuali dua item UI di §10 yang memang menunggu uji laptop lain)
- [x] Semua tabel dan angka berasal dari Run ID final (F1); ablation §9 diberi label sendiri
- [x] `pytest -q` = 25 passed, 0 skipped setelah F1
- [x] Jumlah fitur konsisten (15 input, 47 setelah encoding, 26 komponen PCA di seluruh dokumen)
- [x] Arahan target 85% dicatat sebagai arahan lisan dosen/asisten (tidak ada screenshot, sesuai keputusan kelompok)
- [ ] Setiap kesimpulan di bagian 11 menunjuk angka dan nomor tabel/gambar — diisi saat menulis laporan
- [ ] Keterbatasan (CNN tabular, SMOTE one-hot, satu seed, `duration` dibuang, waktu bergantung hardware) sudah masuk bab kesimpulan — diisi saat menulis laporan
