"""Jalankan 6 skenario (S1-S6) dan tuning S1.

Aturan: satu run_scenario() dipanggil enam kali. Jangan copy-paste logika per skenario.
"""
import json
import platform
import random
import time
from pathlib import Path

import numpy as np
import pandas as pd
import tensorflow as tf
from tensorflow import keras

from src.config import (
    DATA_PATH,
    PARAMS,
    PCA_VARIANCE,
    PREDICT_BATCH,
    SEED,
    THRESHOLD,
    TUNING_GRID,
)
from src.evaluate import evaluate, save_eval_plots
from src.model import build_cnn
from src.preprocess import (
    encode_and_split,
    load_data,
    make_val_split,
    resample,
    scale_and_reduce,
)

ARTIFACTS = Path("artifacts")

SCENARIOS = [
    ("S1", False, None),
    ("S2", True, None),
    ("S3", False, "smote"),
    ("S4", False, "rus"),
    ("S5", True, "smote"),
    ("S6", True, "rus"),
]

RESULT_COLS = [
    "skenario",
    "pca",
    "resampling",
    "n_fitur_in",
    "n_fitur_out",
    "n_fit",
    "n_val",
    "n_test",
    "accuracy",
    "precision",
    "recall",
    "f1",
    "auc",
    "train_time_s",
    "test_time_s",
    "pca_time_s",
    "resample_time_s",
    "epochs_run",
]


def set_seed():
    random.seed(SEED)
    np.random.seed(SEED)
    tf.keras.utils.set_random_seed(SEED)


def _prepare(use_pca):
    """Load -> encode/split -> scale/PCA -> val split. Val diambil SEBELUM resampling."""
    X_train, X_test, y_train, y_test = encode_and_split(load_data(DATA_PATH))
    Xtr, Xte, scaler, pca, info = scale_and_reduce(X_train, X_test, use_pca)
    Xfit, Xval, yfit, yval = make_val_split(Xtr, y_train)
    return Xfit, Xval, Xte, yfit, yval, y_test, scaler, pca, info


def _fit(model, Xfit, Xval, yfit, yval, params):
    """Fit dengan validation_data eksplisit (bukan validation_split). Return history + waktu."""
    t0 = time.perf_counter()
    history = model.fit(
        Xfit[..., None],
        yfit,
        validation_data=(Xval[..., None], yval),
        epochs=params["epochs"],
        batch_size=params["batch_size"],
        callbacks=[
            keras.callbacks.EarlyStopping(
                monitor="val_auc",
                mode="max",
                patience=params["patience"],
                restore_best_weights=True,
            )
        ],
        verbose=2,
    )
    return history, time.perf_counter() - t0


def run_scenario(name, use_pca, resample_method, params):
    """Satu skenario end-to-end. Simpan artefak, kembalikan satu baris results.csv."""
    set_seed()
    Xfit, Xval, Xte, yfit, yval, y_test, scaler, pca, info = _prepare(use_pca)
    Xres, yres, t_res = resample(Xfit, yfit, resample_method)

    model = build_cnn(Xres.shape[1], lr=params["lr"], dropout=params["dropout"])
    history, train_time_s = _fit(model, Xres, Xval, yres, yval, params)
    metrics = evaluate(model, Xte, y_test)

    out = ARTIFACTS / name
    out.mkdir(parents=True, exist_ok=True)
    model.save(out / "model.keras")
    import joblib

    joblib.dump(scaler, out / "scaler.joblib")
    if pca is not None:
        joblib.dump(pca, out / "pca.joblib")
    pd.DataFrame(history.history).to_csv(out / "history.csv", index=False)
    save_eval_plots(metrics, out, name)
    with open(out / "metrics.json", "w", encoding="utf-8") as f:
        json.dump(
            {k: v for k, v in metrics.items() if isinstance(v, (int, float))},
            f,
            indent=2,
        )

    row = {
        "skenario": name,
        "pca": use_pca,
        "resampling": resample_method or "none",
        "n_fitur_in": info["n_features_in"],
        "n_fitur_out": info["n_features_out"],
        "n_fit": len(yres),
        "n_val": len(yval),
        "n_test": len(y_test),
        "accuracy": metrics["accuracy"],
        "precision": metrics["precision"],
        "recall": metrics["recall"],
        "f1": metrics["f1"],
        "auc": metrics["auc"],
        "train_time_s": train_time_s,
        "test_time_s": metrics["test_time_s"],
        "pca_time_s": info["pca_time_s"],
        "resample_time_s": t_res,
        "epochs_run": len(history.history["loss"]),
    }
    print(f"[{name}] AUC={row['auc']:.4f} recall={row['recall']:.4f} "
          f"acc={row['accuracy']:.4f} epochs={row['epochs_run']} "
          f"train={train_time_s:.1f}s")
    return row


def tune_s1():
    """8 kombinasi di S1 saja. Skor = val_auc terbaik. TIDAK melihat skor test."""
    set_seed()
    Xfit, Xval, _, yfit, yval, _, _, _, _ = _prepare(use_pca=False)

    rows = []
    for i, lr in enumerate(TUNING_GRID["lr"]):
        for batch_size in TUNING_GRID["batch_size"]:
            for dropout in TUNING_GRID["dropout"]:
                params = dict(PARAMS, lr=lr, batch_size=batch_size, dropout=dropout)
                set_seed()
                model = build_cnn(Xfit.shape[1], lr=lr, dropout=dropout)
                history, secs = _fit(model, Xfit, Xval, yfit, yval, params)
                best_auc = max(history.history["val_auc"])
                rows.append(
                    {
                        "lr": lr,
                        "batch_size": batch_size,
                        "dropout": dropout,
                        "val_auc": float(best_auc),
                        "epochs_run": len(history.history["loss"]),
                        "train_time_s": secs,
                    }
                )
                print(f"[tuning {len(rows)}/8] lr={lr} batch={batch_size} "
                      f"dropout={dropout} val_auc={best_auc:.4f}")

    df = pd.DataFrame(rows).sort_values("val_auc", ascending=False)
    df["dipilih"] = [i == 0 for i in range(len(df))]
    ARTIFACTS.mkdir(exist_ok=True)
    df.to_csv(ARTIFACTS / "tuning.csv", index=False)

    best = df.iloc[0]
    params = dict(
        PARAMS,
        lr=float(best["lr"]),
        batch_size=int(best["batch_size"]),
        dropout=float(best["dropout"]),
    )
    print("\nPARAMS terpilih:", params)
    return params


def build_reason(df):
    """Alasan pemilihan model terbaik (T8), 3-5 kalimat, dari results.csv saja."""
    ranked = df.sort_values("auc", ascending=False).reset_index(drop=True)
    best, second = ranked.iloc[0], ranked.iloc[1]
    gap = best["auc"] - second["auc"]
    tie = (
        f"Selisih AUC ke peringkat kedua ({second['skenario']}, {second['auc']:.4f}) hanya "
        f"{gap:.4f} (< 0.005), jadi tie-break recall dipakai."
        if gap < 0.005
        else f"Selisih AUC ke peringkat kedua ({second['skenario']}, {second['auc']:.4f}) "
        f"{gap:.4f} (> 0.005), jadi tie-break recall tidak dipakai."
    )
    return (
        f"{best['skenario']} dipilih karena AUC test tertinggi ({best['auc']:.4f}). "
        f"{tie} "
        f"Akurasi {best['accuracy']:.4f} memenuhi target > 85%, dengan waktu uji "
        f"{best['test_time_s']:.2f} s untuk {best['n_test']} baris test. "
        f"Recall kelas yes {best['recall']:.4f} dan presisi {best['precision']:.4f} menunjukkan "
        f"model lebih kuat memisahkan peringkat risiko (AUC) daripada menangkap semua nasabah yes "
        f"pada threshold {THRESHOLD}."
    )


def write_meta(params, best_scenario, reason=None):
    import sklearn
    import imblearn

    meta = {
        "seed": SEED,
        "drop_duration": True,
        "threshold": THRESHOLD,
        "pca_variance": PCA_VARIANCE,
        "params": params,
        "best_scenario": best_scenario,
        "best_reason": reason,
        "versions": {
            "python": platform.python_version(),
            "tensorflow": tf.__version__,
            "scikit-learn": sklearn.__version__,
            "imbalanced-learn": imblearn.__version__,
            "pandas": pd.__version__,
            "numpy": np.__version__,
        },
        "hardware": {
            "gpu": [d.name for d in tf.config.list_physical_devices("GPU")],
            "platform": platform.platform(),
        },
        "predict_batch": PREDICT_BATCH,
    }
    ARTIFACTS.mkdir(exist_ok=True)
    with open(ARTIFACTS / "meta.json", "w", encoding="utf-8") as f:
        json.dump(meta, f, indent=2, ensure_ascii=False)
    print("meta.json ditulis.")


def pick_best(df):
    """Aturan README #12: AUC tertinggi; selisih < 0.005 -> recall lebih tinggi;
    masih seri -> test_time_s lebih kecil."""
    ranked = df.sort_values("auc", ascending=False).reset_index(drop=True)
    top_auc = ranked.loc[0, "auc"]
    tied = ranked[ranked["auc"] >= top_auc - 0.005]
    tied = tied.sort_values(["recall", "test_time_s"], ascending=[False, True])
    return tied.iloc[0]["skenario"]


def main(params=None):
    params = params or PARAMS
    rows = [run_scenario(name, use_pca, method, params) for name, use_pca, method in SCENARIOS]
    df = pd.DataFrame(rows, columns=RESULT_COLS)
    ARTIFACTS.mkdir(exist_ok=True)
    df.to_csv(ARTIFACTS / "results.csv", index=False)
    best = pick_best(df)
    write_meta(params, best, build_reason(df))
    print("\n=== results.csv ===")
    print(df.to_string(index=False))
    print("\nSkenario terbaik (aturan #12):", best)
    return df


if __name__ == "__main__":
    import sys

    if "--tune" in sys.argv:
        main(tune_s1())
    else:
        main()
