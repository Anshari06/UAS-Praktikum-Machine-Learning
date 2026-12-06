import json
import os
import time

import pandas as pd
from imblearn.over_sampling import SMOTE
from imblearn.under_sampling import RandomUnderSampler
from sklearn.decomposition import PCA
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import MinMaxScaler

from src.config import (
    BINARY_COLS,
    DATA_PATH,
    DROP_COLS,
    NUMERIC_COLS,
    ONEHOT_COLS,
    PCA_VARIANCE,
    SEED,
    TEST_SIZE,
    VAL_SIZE,
)


def load_data(path=DATA_PATH, drop_duration=True):
    """Baca CSV (sep=';'), map y: no->0, yes->1, buang 'duration' bila drop_duration.
    Cetak jumlah NaN per kolom dan jumlah 'unknown' per kolom kategorikal.
    Tidak menghapus 'unknown' (diperlakukan sebagai kategori)."""
    df = pd.read_csv(path, sep=";")
    df["y"] = df["y"].map({"no": 0, "yes": 1}).astype("int8")
    if drop_duration:
        df = df.drop(columns=DROP_COLS)
    print("Jumlah NaN per kolom:")
    print(df.isna().sum().to_string())
    print("\nJumlah 'unknown' per kolom kategorikal:")
    print(df[ONEHOT_COLS].eq("unknown").sum().to_string())
    return df


def encode_and_split(df):
    """One-hot 6 kolom kategorikal + map biner, simpan columns.json dan categories.json,
    split 80/20 stratify. Return X_train, X_test, y_train, y_test (belum di-scale)."""
    df = df.copy()
    for col in BINARY_COLS:
        assert set(df[col].unique()) <= {"yes", "no"}, f"{col} bukan yes/no"
        df[col] = df[col].map({"no": 0, "yes": 1}).astype("float32")

    dummies = pd.get_dummies(df[ONEHOT_COLS], drop_first=False, dtype="float32")
    X = pd.concat([df[NUMERIC_COLS + BINARY_COLS].astype("float32"), dummies], axis=1)
    y = df["y"]

    os.makedirs("artifacts", exist_ok=True)
    with open("artifacts/columns.json", "w", encoding="utf-8") as f:
        json.dump(list(X.columns), f, indent=2)
    categories = {c: sorted(df[c].unique().tolist()) for c in ONEHOT_COLS}
    categories.update({c: ["no", "yes"] for c in BINARY_COLS})
    with open("artifacts/categories.json", "w", encoding="utf-8") as f:
        json.dump(categories, f, indent=2)

    return train_test_split(
        X, y, test_size=TEST_SIZE, stratify=y, random_state=SEED
    )


def scale_and_reduce(X_train, X_test, use_pca):
    """MinMaxScaler.fit(X_train) -> transform keduanya.
    Jika use_pca: PCA(PCA_VARIANCE).fit(train) -> transform keduanya."""
    scaler = MinMaxScaler()
    Xtr = scaler.fit_transform(X_train)
    Xte = scaler.transform(X_test)
    info = {"n_features_in": Xtr.shape[1], "n_features_out": Xtr.shape[1], "pca_time_s": 0.0}

    pca = None
    if use_pca:
        t0 = time.perf_counter()
        pca = PCA(n_components=PCA_VARIANCE, random_state=SEED)
        Xtr = pca.fit_transform(Xtr)
        Xte = pca.transform(Xte)
        info["pca_time_s"] = time.perf_counter() - t0
        info["n_features_out"] = Xtr.shape[1]
    return Xtr, Xte, scaler, pca, info


def make_val_split(Xtr, ytr, val_size=VAL_SIZE):
    """Split val dari train (stratify). Dipanggil setelah scale, sebelum resample."""
    return train_test_split(
        Xtr, ytr, test_size=val_size, stratify=ytr, random_state=SEED
    )


def resample(Xfit, yfit, method):
    """method in {None, 'smote', 'rus'}. Hanya untuk bagian fit."""
    if method is None:
        return Xfit, yfit, 0.0
    t0 = time.perf_counter()
    if method == "smote":
        sampler = SMOTE(random_state=SEED, k_neighbors=5, sampling_strategy="auto")
    elif method == "rus":
        sampler = RandomUnderSampler(random_state=SEED, sampling_strategy="auto")
    else:
        raise ValueError(f"method tidak dikenal: {method}")
    Xres, yres = sampler.fit_resample(Xfit, yfit)
    return Xres, yres, time.perf_counter() - t0
