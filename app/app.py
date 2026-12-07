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


@st.cache_resource
def load_model():
    folder = ART / BEST
    model = keras.models.load_model(folder / "model.keras")
    scaler = joblib.load(folder / "scaler.joblib")
    pca_path = folder / "pca.joblib"
    pca = joblib.load(pca_path) if pca_path.exists() else None
    return model, scaler, pca


def build_form():
    raw = {}
    st.subheader("Data nasabah")
    col1, col2, col3 = st.columns(3)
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
    with col3:
        raw["contact"] = st.selectbox("Jenis kontak", CATEGORIES["contact"])
        raw["month"] = st.selectbox("Bulan kontak terakhir", CATEGORIES["month"])
        raw["poutcome"] = st.selectbox("Hasil kampanye sebelumnya", CATEGORIES["poutcome"])
        raw["day"] = st.number_input("Tanggal kontak terakhir", *NUMERIC["day"][:2], NUMERIC["day"][2])
        raw["campaign"] = st.number_input("Jumlah kontak di kampanye ini", *NUMERIC["campaign"][:2], NUMERIC["campaign"][2])
        raw["pdays"] = st.number_input("Hari sejak kontak sebelumnya", *NUMERIC["pdays"][:2], NUMERIC["pdays"][2])
        raw["previous"] = st.number_input("Jumlah kontak sebelumnya", *NUMERIC["previous"][:2], NUMERIC["previous"][2])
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
