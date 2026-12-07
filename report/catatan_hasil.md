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
| Commit hash run FINAL | ........ | `git rev-parse --short HEAD` | ☐ |
| Tanggal run FINAL | ........ | | ☐ |
| Hardware run FINAL | ........ (mis. Colab T4 / CPU) | `artifacts/meta.json` | ☐ |
| Versi library | python 3.10.6 / tensorflow 2.17.0 / scikit-learn 1.5.2 / imbalanced-learn 0.12.4 / pandas 2.2.3 / numpy 1.26.4 | `requirements.txt` + `pip` venv lokal | ◐ |
| Seed | 42 | `src/config.py` | ✓ |
| `duration` | dibuang di semua skenario | README #3 | ✓ |
| Split | 80/20, stratify; validation 10% dari train, diambil sebelum resampling | `src/config.py` | ✓ |
| PCA | `n_components=0.95`, fit train saja | `src/config.py` | ✓ |
| Threshold | 0,5 | `src/config.py` | ✓ |
| Hyperparameter terkunci (`PARAMS`) | lr ........ / batch ........ / dropout ........ / epochs 50 / patience 7 | hasil tuning (bagian 7) | ☐ |
| Early stopping | `monitor='val_auc'`, `mode='max'`, `restore_best_weights=True` | `src/run_scenarios.py` | ☐ (belum dibuat) |
| Aturan target akurasi > 85% | Cukup **minimal salah satu** dari 6 skenario (informasi PJMK) | Bukti: ........ (screenshot/chat, tanggal ........) | ◐ |

> Soal hanya menulis "Akurasi minimal > 85%" tanpa menjelaskan cakupannya. Jawaban PJMK **harus ada buktinya** (simpan screenshot di `report/bukti/`).
> Implikasi untuk analisis: S1/S2 diharapkan jadi penjamin target. S3–S6 boleh di bawah 85% akibat resampling, tapi angkanya dicatat dan dijelaskan, bukan diutak-atik dengan skor test.

---

## 2. Log run

| Run ID | Tanggal | Commit | Hardware | Skenario | Tujuan | Hasil singkat | Status |
|---|---|---|---|---|---|---|---|
| D1 | | | | | debug | | dibuang |
| T1 | | | | S1 (8 kombinasi) | tuning | | tuning |
| **F1** | | | | S1–S6 satu sesi | **final** | | **FINAL** |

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
| Hasil `pytest` | 11 passed, 1 skipped (T2+T4). Ulang setelah F1: ........ | `pytest -q` | ◐ |

> **Tes yang skip** = `test_test_size_identical_across_scenarios` (butuh `results.csv`). Jalankan `pytest -q` lagi setelah F1 selesai; target akhir **12 passed, 0 skipped**. Catat hasilnya di baris terakhir.

---

## 5. Ekstraksi fitur — PCA

| Item | Nilai | Sumber | Status |
|---|---|---|---|
| Fitur sebelum PCA | 47 | `scale_and_reduce` info | ✓ |
| Komponen untuk 95% variansi | 26 | `pca.n_components_`, `01_eda.ipynb` §6 | ✓ |
| Variansi kumulatif tepat | 0.9545 | `pca.explained_variance_ratio_.sum()` | ✓ |
| Waktu PCA (`pca_time_s`) | ........ | `results.csv` | ☐ |

Gambar: `report/figures/pca_explained_variance.png` (dengan garis 95%)

---

## 6. Penanganan imbalanced

| Skenario | Metode | n_fit sebelum | n_fit sesudah | Distribusi sesudah | Waktu (`resample_time_s`) | Status |
|---|---|---|---|---|---|---|
| S3 | SMOTE | 32.551 | 57.486 | 50:50 | 0.23 (venv lokal, bukan F1) | ✓ |
| S4 | RUS | 32.551 | 7.616 | 50:50 | 0.01 (venv lokal, bukan F1) | ✓ |
| S5 | SMOTE (setelah PCA) | 32.551 | 57.486 | 50:50 | ........ | ✓ (jumlah baris; waktu ☐) |
| S6 | RUS (setelah PCA) | 32.551 | 7.616 | 50:50 | ........ | ✓ (jumlah baris; waktu ☐) |

Catatan: val dan test **tidak** di-resample (cek `n_val` dan `n_test` di `results.csv`). Waktu di atas dari venv lokal CPU untuk sanity check — waktu resampling resmi diambil dari Run F1 di `results.csv`.
PCA tidak mengubah jumlah baris, jadi S5 = S3 dan S6 = S4 dalam jumlah baris (sudah diverifikasi).

---

## 7. Arsitektur dan tuning

Arsitektur: Conv1D(64,3) → BN → MaxPool(2) → Conv1D(128,3) → BN → MaxPool(2) → Dropout → Flatten → Dense(64) → Dropout → Dense(1, sigmoid). Kode: `src/model.py` (tugas T4; tes `test_build_cnn_shapes` lolos).

Tuning di S1 saja, skor = `val_auc` terbaik (bukan skor test). Sumber: `artifacts/tuning.csv`.

| # | lr | batch | dropout | val_auc terbaik | epoch berjalan | Waktu (s) | Dipilih |
|---|---|---|---|---|---|---|---|
| 1 | 0.001 | 32 | 0.3 | | | | |
| 2 | 0.001 | 32 | 0.5 | | | | |
| 3 | 0.001 | 64 | 0.3 | | | | |
| 4 | 0.001 | 64 | 0.5 | | | | |
| 5 | 0.0005 | 32 | 0.3 | | | | |
| 6 | 0.0005 | 32 | 0.5 | | | | |
| 7 | 0.0005 | 64 | 0.3 | | | | |
| 8 | 0.0005 | 64 | 0.5 | | | | |

Terpilih: ........ Alasan (2–3 kalimat, merujuk angka di tabel): ........

---

## 8. Hasil S1–S6 (inti laporan)

> **Bagian ini di-generate oleh `scripts/catatan.py` dari `artifacts/results.csv`. Jangan diketik tangan.**

### 8.1 Tabel utama

```
(jalankan setelah F1: python scripts/catatan.py)
```

### 8.2 Selisih terhadap S1

```
(jalankan setelah F1)
```

### 8.3 Pemeriksaan keabsahan hasil (isi setelah F1)

| Cek | Hasil | Status |
|---|---|---|
| `n_test` identik di S1–S6 | | ☐ |
| `n_val` kurang lebih sama di S1–S6 | | ☐ |
| `n_fit` naik di S3/S5 dan turun di S4/S6 dibanding S1 | | ☐ |
| Semua skenario dari satu Run ID dan satu hardware | | ☐ |
| Ada skenario dengan akurasi > 85% (target: minimal satu) | | ☐ |
| `epochs_run` masuk akal (tidak selalu 50, tidak selalu 1) | | ☐ |

### 8.4 Observasi per skenario (tulis apa yang terlihat, bukan interpretasi)

| Skenario | Observasi (merujuk angka/kurva) | Anomali? |
|---|---|---|
| S1 | | |
| S2 | | |
| S3 | | |
| S4 | | |
| S5 | | |
| S6 | | |

---

## 9. Ablation `duration` (dengan vs tanpa)

Pipeline sama (S1), hanya `duration` yang berbeda. **Tidak masuk `results.csv`.**

| Konfigurasi | Akurasi | Presisi | Recall | AUC | Fitur masuk | Sumber | Status |
|---|---|---|---|---|---|---|---|
| Tanpa `duration` (dipakai) | | | | | 47 | | ☐ |
| Dengan `duration` | | | | | 48 | | ☐ |

Kesimpulan (hanya dari angka di atas): ........
Alasan tetap dibuang: tidak tersedia saat prediksi (durasi baru diketahui setelah telepon selesai).

---

## 10. Model terbaik dan UI

Aturan (README #12): AUC tertinggi → selisih < 0,005 pilih recall kelas "yes" lebih tinggi → masih seri pilih `test_time_s` lebih kecil.

> Tabel peringkat di-generate oleh `scripts/catatan.py` setelah F1.

| Peringkat | Skenario | AUC | Recall | test_time_s | Selisih AUC ke peringkat 1 |
|---|---|---|---|---|---|
| 1 | | | | | 0 |
| 2 | | | | | |
| 3 | | | | | |

Terpilih: ........ Alasan (3–5 kalimat, merujuk tabel): ........

Uji UI dengan 5 input:

| # | Input (ringkas) | Label asli | Probabilitas "yes" | Prediksi | Masuk akal? |
|---|---|---|---|---|---|
| 1 | (yes asli) | yes | | | |
| 2 | (yes asli) | yes | | | |
| 3 | (no asli) | no | | | |
| 4 | (no asli) | no | | | |
| 5 | (ekstrem) | - | | | |

- [ ] Diuji dari `git clone` bersih di laptop yang berbeda dari yang membuat UI (nama: ........ , tanggal: ........)
- Screenshot: `report/figures/ui_*.png`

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

---

## 13. Daftar gambar

| File | Isi | Bab laporan | Dibuat di | Ada? |
|---|---|---|---|---|
| `distribusi_kelas.png` | Distribusi kelas target | 2 | `01_eda.ipynb` §1 | ✓ |
| `unknown_per_kolom.png` | Jumlah `unknown` per kolom | 2 | `01_eda.ipynb` §3 | ✓ |
| `korelasi_numerik.png` | Korelasi fitur numerik + target | 2 | `01_eda.ipynb` §4 | ✓ |
| `pca_explained_variance.png` | Explained variance + garis 95% | 4 | `01_eda.ipynb` §6 | ✓ |
| `class_dist_before_after.png` | Distribusi kelas sebelum/sesudah resampling | 5 | belum dibuat | ☐ |
| `arsitektur.png` | Diagram 1D-CNN | 6 | belum dibuat | ☐ |
| `curve_S1.png` ... `curve_S6.png` | Kurva loss/AUC train vs val | 7 | T7 | ☐ |
| `roc_all.png` | ROC S1–S6 dalam satu grafik | 7 | T7 | ☐ |
| `cm_best.png` | Confusion matrix model terbaik | 7 | T7 | ☐ |
| `bar_metrics.png` | Recall dan AUC antar skenario | 8 | T10 | ☐ |
| `bar_time.png` | Waktu training dan testing antar skenario | 8 | T10 | ☐ |
| `ui_*.png` | Screenshot UI | 9 | T9 | ☐ |

---

## 14. Cek akhir sebelum angka dipindah ke laporan

- [ ] Semua angka berstatus ✓ (tidak ada ◐ atau ☐ yang tersisa di tabel yang akan dipakai)
- [ ] Semua tabel dan angka berasal dari Run ID final (F1)
- [ ] `pytest -q` = 12 passed, 0 skipped setelah F1
- [ ] Jumlah fitur konsisten (15 input, 47 setelah encoding, 26 komponen PCA di seluruh dokumen)
- [ ] Bukti jawaban PJMK (target 85%) tersimpan di `report/bukti/`
- [ ] Setiap kesimpulan di bagian 11 menunjuk angka dan nomor tabel/gambar
- [ ] Keterbatasan (CNN tabular, SMOTE one-hot, satu seed, `duration` dibuang, waktu bergantung hardware) sudah masuk bab kesimpulan
