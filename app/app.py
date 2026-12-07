"""UI Streamlit: prediksi nasabah berlangganan deposito (yes/no).

Jalankan dari root repo:  streamlit run app/app.py
Model = skenario terbaik di artifacts/meta.json; pipeline di src/predict.py.
"""
import json
import sys
from pathlib import Path

import joblib
import pandas as pd
import streamlit as st
from tensorflow import keras

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from src.predict import predict_proba, to_label  # noqa: E402

ART = ROOT / "artifacts"
META = json.loads((ART / "meta.json").read_text(encoding="utf-8"))
COLUMNS = json.loads((ART / "columns.json").read_text(encoding="utf-8"))
CATEGORIES = json.loads((ART / "categories.json").read_text(encoding="utf-8"))
RESULTS = pd.read_csv(ART / "results.csv")
BEST = META["best_scenario"]
METRICS = RESULTS.loc[RESULTS["skenario"] == BEST].iloc[0]

# Rentang dari EDA (data/bank-full.csv), dipakai sebagai batas input.
NUMERIC = {
    "age": (18, 95, 40, "Usia (tahun)"),
    "balance": (-8019, 102127, 500, "Saldo rata-rata (EUR)"),
    "day": (1, 31, 15, "Tanggal kontak terakhir"),
    "campaign": (1, 63, 2, "Jumlah kontak di kampanye ini"),
    "pdays": (-1, 871, -1, "Hari sejak kontak sebelumnya (-1 = belum pernah)"),
    "previous": (0, 275, 0, "Jumlah kontak sebelum kampanye ini"),
}
BINARY = ["default", "housing", "loan"]
CATEGORICAL = ["job", "marital", "education", "contact", "month", "poutcome"]

# Nilai bawaan field "Detail kampanye" — metadata kampanye, bukan atribut nasabah.
# Dipakai sebagai `value=`/`index=` dan disebut ulang di caption supaya hasil bisa dijelaskan.
DEFAULT_KAMPANYE = {
    "contact": "cellular",
    "month": "may",
    "day": 15,
    "campaign": 1,
    "pdays": -1,
    "previous": 0,
    "poutcome": "unknown",
}


@st.cache_resource
def load_model():
    folder = ART / BEST
    model = keras.models.load_model(folder / "model.keras")
    scaler = joblib.load(folder / "scaler.joblib")
    pca_path = folder / "pca.joblib"
    pca = joblib.load(pca_path) if pca_path.exists() else None
    return model, scaler, pca


def select(name, label):
    return st.selectbox(label, CATEGORIES[name], index=CATEGORIES[name].index(DEFAULT_KAMPANYE[name]))


def build_form():
    raw = {}
    st.subheader("Data nasabah")
    col1, col2 = st.columns(2)
    with col1:
        raw["age"] = st.number_input("Usia (tahun)", *NUMERIC["age"][:2], NUMERIC["age"][2])
        raw["job"] = st.selectbox("Pekerjaan", CATEGORIES["job"])
        raw["marital"] = st.selectbox("Status pernikahan", CATEGORIES["marital"])
        raw["education"] = st.selectbox("Pendidikan", CATEGORIES["education"])
    with col2:
        raw["balance"] = st.number_input("Saldo rata-rata (EUR)", *NUMERIC["balance"][:2], NUMERIC["balance"][2])
        raw["default"] = st.selectbox("Pernah gagal bayar?", ["no", "yes"])
        raw["housing"] = st.selectbox("Punya kredit rumah?", ["no", "yes"])
        raw["loan"] = st.selectbox("Punya pinjaman pribadi?", ["no", "yes"])

    with st.expander("Detail kampanye (7 field)"):
        c1, c2, c3 = st.columns(3)
        with c1:
            raw["contact"] = select("contact", "Jenis kontak")
            raw["month"] = select("month", "Bulan kontak terakhir")
            raw["poutcome"] = select("poutcome", "Hasil kampanye sebelumnya")
        with c2:
            raw["day"] = st.number_input("Tanggal kontak terakhir", *NUMERIC["day"][:2], DEFAULT_KAMPANYE["day"])
            raw["campaign"] = st.number_input("Jumlah kontak di kampanye ini", *NUMERIC["campaign"][:2],
                                             DEFAULT_KAMPANYE["campaign"])
        with c3:
            raw["pdays"] = st.number_input("Hari sejak kontak sebelumnya", *NUMERIC["pdays"][:2],
                                          DEFAULT_KAMPANYE["pdays"])
            raw["previous"] = st.number_input("Jumlah kontak sebelumnya", *NUMERIC["previous"][:2],
                                             DEFAULT_KAMPANYE["previous"])
    return raw


def validate(raw):
    for name, (low, high, *_rest) in NUMERIC.items():
        if not low <= raw[name] <= high:
            return f"{name} harus di antara {low} dan {high} (sekarang {raw[name]})."
    for name in BINARY:
        if raw[name] not in {"yes", "no"}:
            return f"{name} harus 'yes' atau 'no'."
    for name in CATEGORICAL:
        if raw[name] not in CATEGORIES[name]:
            return f"{name} '{raw[name]}' tidak dikenal model."
    return None


def main():
    st.set_page_config(page_title="Prediksi Deposito — Kelompok 1", page_icon="🏦", layout="wide")
    st.title("Prediksi Nasabah Berlangganan Deposito")
    st.caption(
        f"Model: {BEST} (1D-CNN) — AUC {METRICS['auc']:.4f}, akurasi {METRICS['accuracy']:.4f}, "
        f"recall {METRICS['recall']:.4f} pada {int(METRICS['n_fit'])} baris latih. "
        f"Fitur `duration` tidak dipakai karena belum diketahui saat prediksi."
    )
    k1, k2, k3, k4 = st.columns(4)
    k1.metric("Akurasi", f"{METRICS['accuracy']:.4f}")
    k2.metric("Presisi", f"{METRICS['precision']:.4f}")
    k3.metric("Recall", f"{METRICS['recall']:.4f}")
    k4.metric("AUC", f"{METRICS['auc']:.4f}")

    model, scaler, pca = load_model()
    raw = build_form()
    d = DEFAULT_KAMPANYE
    st.caption(
        f"Field di 'Detail kampanye' memakai nilai bawaan: contact={d['contact']}, month={d['month']}, "
        f"day={d['day']}, campaign={d['campaign']}, pdays={d['pdays']} (belum pernah dikontak), "
        f"previous={d['previous']}, poutcome={d['poutcome']} — buka expander untuk mengubah."
    )
    st.caption("Contoh uji: **NO** → biarkan semua nilai bawaan, langsung klik Prediksi (p = 0,2164). "
               "**YES** → age 65, job retired, balance 3000, lalu di Detail kampanye: month sep, "
               "poutcome success (p = 0,6844). Lihat README bagian 7 untuk patokan lengkap.")
    if st.button("Prediksi", type="primary"):
        error = validate(raw)
        if error:
            st.error(error)
            return
        prob = predict_proba(model, scaler, pca, raw, COLUMNS)
        label = to_label(prob)
        left, right = st.columns(2)
        left.metric('Probabilitas "yes"', f"{prob:.4f}")
        right.metric("Prediksi", label.upper())
        if label == "yes":
            st.success("Nasabah diprediksi BERLANGGANAN deposito.")
        else:
            st.warning("Nasabah diprediksi TIDAK berlangganan deposito.")
        st.caption(f"Threshold keputusan 0,5. Probabilitas ≥ 0,5 → yes.")
    with st.expander("Kenapa tidak ada kolom duration?"):
        st.write(
            "`duration` = lama panggilan terakhir, baru diketahui setelah telepon selesai. "
            "Memakainya akan membuat model tidak bisa dipakai sebelum menghubungi nasabah."
        )


main()
