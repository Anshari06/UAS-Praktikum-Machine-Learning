# UAS Praktikum Machine Learning — Klasifikasi Nasabah Bank (Kelompok 1)

Proyek ini membandingkan enam skenario klasifikasi nasabah bank menggunakan 1D-CNN. Targetnya memprediksi apakah seorang nasabah akan berlangganan deposito berjangka (`yes`/`no`) berdasarkan data kampanye telemarketing.

## Anggota Kelompok

| Nama | NIM |
|---|---|
| Diaul Haq | 434241074 |
| Muhammad Anshari Shidqi | 434241075 |
| Putri Atika Mahardika Dewi | 434241080 |

## Dataset

Dataset yang digunakan adalah Bank Marketing dari UCI Machine Learning Repository:

https://archive.ics.uci.edu/dataset/222/bank

File `bank-full.csv` berisi 45.211 baris dengan 16 fitur dan target `y`. Kelas `yes` hanya sekitar 11,7% dari seluruh data. File dibaca dengan pemisah `;`.

Kolom `duration` dibuang di semua skenario karena durasi telepon baru diketahui setelah panggilan selesai, sehingga tidak tersedia saat prediksi. Setelah dibuang, tersisa 15 fitur input.

## Metode

Model utama adalah 1D-CNN dengan ekstraksi fitur PCA serta penanganan ketidakseimbangan kelas memakai SMOTE dan RUS. Setiap skenario hanya memakai satu metode tambahan (PCA, SMOTE, atau RUS), tidak digabung, supaya pengaruh masing-masing metode dapat diukur.

Enam skenario yang dibandingkan:

| Skenario | Alur | PCA | Resampling |
|---|---|---|---|
| S1 Baseline | MinMaxScaler → 1D-CNN → Evaluasi | tidak | tidak |
| S2 Ekstraksi fitur | MinMaxScaler → PCA → 1D-CNN → Evaluasi | ya | tidak |
| S3 Imbalanced 1 | MinMaxScaler → SMOTE → 1D-CNN → Evaluasi | tidak | SMOTE |
| S4 Imbalanced 2 | MinMaxScaler → RUS → 1D-CNN → Evaluasi | tidak | RUS |
| S5 PCA + Imbalanced 1 | MinMaxScaler → PCA → SMOTE → 1D-CNN → Evaluasi | ya | SMOTE |
| S6 PCA + Imbalanced 2 | MinMaxScaler → PCA → RUS → 1D-CNN → Evaluasi | ya | RUS |

Semua skenario diawali pengecekan missing value. Metrik yang dilaporkan: akurasi, presisi, recall, F1, AUC/ROC, waktu training, dan waktu testing. Target akurasi di atas 85% terpenuhi oleh S1 dan S2 dengan akurasi 89,20%.

## Keputusan Eksperimen

| Aspek | Ketentuan |
|---|---|
| Target | `y`: `no` = 0, `yes` = 1 |
| Split | 80/20, stratified, `random_state=42` |
| Validation set | 10% dari data train, stratified, diambil sebelum resampling |
| Seed | 42 |
| PCA | `n_components=0.95`, fit hanya pada data train |
| SMOTE / RUS | S3 dan S5 memakai SMOTE; S4 dan S6 memakai RUS |
| Arsitektur | 2 blok Conv1D (64 → 128) + BatchNorm + Dropout + Dense(64) + Sigmoid |
| Early stopping | `monitor='val_auc'`, `mode='max'`, patience 7 |
| Tuning | Hanya pada S1 (8 kombinasi), parameter terbaik dipakai untuk S2–S6 |
| Pemilihan model terbaik | AUC test tertinggi; selisih < 0,005 memakai recall kelas `yes` lebih tinggi; jika tetap seri memakai `test_time_s` lebih kecil |
| Threshold klasifikasi | 0,5 |

Parameter terbaik S1: `lr=0,0005`, `batch_size=32`, `dropout=0,3`. Model terbaik untuk UI adalah S1 dengan AUC test 0,7918, tercatat di `artifacts/meta.json`.

## Struktur Repositori

```
.
├── README.md
├── requirements.txt
├── pytest.ini
├── data/
│   └── bank-full.csv
├── src/
│   ├── config.py
│   ├── preprocess.py
│   ├── model.py
│   ├── evaluate.py
│   ├── run_scenarios.py
│   └── predict.py
├── scripts/
│   ├── catatan.py
│   ├── figures.py
│   ├── ablation_duration.py
│   └── patch_keras_compat.py
├── tests/
│   └── test_*.py
├── notebooks/
│   ├── 01_eda.ipynb
│   └── 02_experiments.ipynb
├── artifacts/
│   ├── columns.json
│   ├── categories.json
│   ├── meta.json
│   ├── results.csv
│   ├── tuning.csv
│   ├── ablation_duration.csv
│   ├── ui_test_rows.json
│   └── S1/ ... S6/
├── app/
│   └── app.py
└── report/
    ├── catatan_hasil.md
    └── figures/
```

## Instalasi

```bash
git clone https://github.com/Anshari06/UAS-Praktikum-Machine-Learning.git
cd UAS-Praktikum-Machine-Learning
python -m venv .venv
source .venv/bin/activate        # Windows: .venv\Scripts\activate
pip install -r requirements.txt
```

Eksperimen final dijalankan di Google Colab dengan GPU dalam satu sesi dan satu mesin yang sama agar perbandingan waktu komputasi adil.

Versi library di `requirements.txt` mengikuti environment Run F1 (Colab, TensorFlow 2.21.0) dan tercatat di `artifacts/meta.json`. Model di `artifacts/S*/` sudah dinormalisasi dengan `scripts/patch_keras_compat.py` sehingga tetap bisa dimuat di TensorFlow 2.17. Semua tes lolos di TF 2.17 dan 2.21.

## Menjalankan Aplikasi

```bash
streamlit run app/app.py
```

UI memakai skenario terbaik dari `artifacts/meta.json` (S1) dan menampilkan metrik test-nya. Tidak ada resampling saat inferensi.

## Pengujian

```bash
pytest
```

Panduan singkat verifikasi UI terhadap model S1 di `artifacts/S1/`. Field yang tidak disebut tetap memakai nilai bawaan UI: age 40, balance 500, job admin., marital divorced, education primary, default/housing/loan no, contact cellular, month may, poutcome unknown, day 15, campaign 1, pdays −1, previous 0.

| # | Yang diubah | Probabilitas "yes" | Label |
|---|---|---|---|
| 1 | tidak ada (semua bawaan) | 0,2164 | NO |
| 2 | age 65, job `retired`, balance 3000, month `sep`, poutcome `success` | 0,6844 | YES |
| 3 | age 95, balance −8019, campaign 63, pdays −1, previous 0 | 0,2223 | NO |

- Tes 1 adalah patokan utama. Jika hasilnya 0,2164 (±0,001), berarti `columns.json`, scaler, model, dan threshold tersambung dengan benar. Jika jauh berbeda, biasanya yang salah `columns.json` atau scaler.
- Label (YES/NO) harus sama. Probabilitas dapat bergeser di 3–4 desimal terakhir antar versi TensorFlow/scikit-learn atau CPU/GPU.
- Patokan ini dikunci di `tests/test_app.py`. Jika model S1 dilatih ulang, angka di tabel dan tes harus diperbarui bersama.
- Ground truth 5 baris uji lengkap tersedia di `artifacts/ui_test_rows.json`.

## Prinsip Pengerjaan

1. Split data terlebih dahulu sebelum scaling, PCA, SMOTE, atau RUS. Data test tidak boleh disentuh oleh proses yang belajar dari data.
2. Pemilihan model terbaik memakai AUC dan recall kelas `yes`, bukan akurasi.
3. Satu fungsi `run_scenario()` dipanggil untuk enam skenario; logika tidak ditulis ulang per skenario.
4. Hyperparameter S2–S6 sama dengan hasil tuning S1. Yang berubah hanya PCA dan resampling.
5. Angka di laporan harus sama dengan `artifacts/results.csv`.

## Status Pengerjaan

| Tugas | Status | Dikerjakan | Catatan |
|---|---|---|---|
| T1 Repo & setup | SELESAI | Anshari06 | github.com/Anshari06/UAS-Praktikum-Machine-Learning |
| T2 Preprocessing | SELESAI | Anshari06 | pytest lolos, 47 fitur setelah encoding |
| T3 EDA | SELESAI | Anshari06 | 4 grafik di `report/figures/` |
| T4 Model | SELESAI | Anshari06 | TF 2.17, 2 tes lolos |
| T5 Evaluasi | SELESAI | Anshari06 | 4 tes, pytest 15 passed |
| T6 Tuning S1 | SELESAI | Anshari06 | 8 kombinasi Colab; lr 5e-4, batch 32, dropout 0,3 |
| T7 Skenario S1–S6 | SELESAI | Anshari06 | Run F1 satu sesi Colab GPU; `results.csv` 6 baris |
| T8 Pilih model terbaik | SELESAI | Anshari06 | S1 (AUC 0,7918), alasan di `meta.json` |
| T9 UI Streamlit | LARI | Anshari06 | kode + 5 input uji lolos; tinggal uji di laptop lain + screenshot |
| T10 Grafik & angka | SELESAI | Anshari06 | `scripts/figures.py`, semua grafik wajib ada |
| T11 Laporan | BELUM | | bahan lengkap di `report/catatan_hasil.md` |
| T12 Final & kumpul | BELUM | | |
