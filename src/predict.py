"""Fitur mentah -> matriks siap prediksi. Dipakai UI dan uji input."""
import numpy as np
import pandas as pd

from src.config import BINARY_COLS, NUMERIC_COLS, ONEHOT_COLS, THRESHOLD


def raw_to_matrix(raw, columns):
    """dict 15 fitur mentah -> DataFrame satu baris, kolom persis `columns.json`.

    Kategori yang tidak ada di data latih tetap jadi kolom 0 lewat reindex.
    Kolom `duration` tidak pernah ada di `columns` (dibuang saat preprocessing).
    """
    df = pd.DataFrame([raw])
    for col in BINARY_COLS:
        df[col] = df[col].map({"no": 0, "yes": 1}).astype("float32")
    dummies = pd.get_dummies(df[ONEHOT_COLS], dtype="float32")
    X = pd.concat([df[NUMERIC_COLS + BINARY_COLS].astype("float32"), dummies], axis=1)
    return X.reindex(columns=columns, fill_value=0).astype("float32")


def predict_proba(model, scaler, pca, raw, columns):
    """Probabilitas kelas "yes" untuk satu baris input mentah (tanpa resampling)."""
    X = scaler.transform(raw_to_matrix(raw, columns))
    if pca is not None:
        X = pca.transform(X)
    return float(np.ravel(model.predict(X[..., None], verbose=0))[0])


def to_label(prob, threshold=THRESHOLD):
    return "yes" if prob >= threshold else "no"
