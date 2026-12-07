"""Grafik wajib laporan dari artifacts/ (T10).

Jalankan: python scripts/figures.py
Output:   report/figures/*.png
"""
import json
import shutil
import sys
from pathlib import Path

import joblib
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from sklearn.metrics import roc_curve
from tensorflow import keras

sys.path.insert(0, ".")
from src.preprocess import encode_and_split, load_data, make_val_split, resample

ART = Path("artifacts")
FIG = Path("report/figures")
FIG.mkdir(parents=True, exist_ok=True)
plt.rcParams.update({"figure.dpi": 120, "font.size": 9, "axes.grid": True,
                     "grid.alpha": 0.3, "axes.spines.top": False, "axes.spines.right": False})
ORDER = ["S1", "S2", "S3", "S4", "S5", "S6"]
COLORS = dict(zip(ORDER, plt.cm.tab10.colors))


def load_test():
    X_train, X_test, y_train, y_test = encode_and_split(load_data("data/bank-full.csv"))
    return X_train, X_test, y_train, np.asarray(y_test)


def test_proba(name, X_test, best_row):
    scaler = joblib.load(ART / name / "scaler.joblib")
    pca_path = ART / name / "pca.joblib"
    pca = joblib.load(pca_path) if pca_path.exists() else None
    model = keras.models.load_model(ART / name / "model.keras")
    X = scaler.transform(X_test)
    if pca is not None:
        X = pca.transform(X)
    return np.ravel(model.predict(X[..., None], batch_size=256, verbose=0))


def curves():
    for name in ORDER:
        h = pd.read_csv(ART / name / "history.csv")
        epochs = np.arange(1, len(h) + 1)
        fig, axes = plt.subplots(1, 2, figsize=(8, 3))
        axes[0].plot(epochs, h["loss"], label="train")
        axes[0].plot(epochs, h["val_loss"], label="validasi")
        axes[0].set_title(f"{name} — loss"); axes[0].set_xlabel("epoch"); axes[0].legend()
        axes[1].plot(epochs, h["auc"], label="train")
        axes[1].plot(epochs, h["val_auc"], label="validasi")
        best = int(h["val_auc"].idxmax()) + 1
        axes[1].axvline(best, ls=":", c="gray", label=f"val_auc terbaik (ep {best})")
        axes[1].set_title(f"{name} — AUC"); axes[1].set_xlabel("epoch"); axes[1].legend()
        fig.tight_layout(); fig.savefig(FIG / f"curve_{name}.png"); plt.close(fig)


def roc_all(X_test, y_test):
    fig, ax = plt.subplots(figsize=(4.8, 4.2))
    res = pd.read_csv(ART / "results.csv").set_index("skenario")
    for name in ORDER:
        fpr, tpr, _ = roc_curve(y_test, test_proba(name, X_test, res.loc[name]))
        ax.plot(fpr, tpr, color=COLORS[name], label=f"{name} (AUC {res.loc[name, 'auc']:.3f})")
    ax.plot([0, 1], [0, 1], "k--", lw=0.8)
    ax.set_xlabel("False positive rate"); ax.set_ylabel("True positive rate")
    ax.set_title("ROC kurva S1–S6 (data test)")
    ax.legend(loc="lower right", fontsize=7)
    fig.tight_layout(); fig.savefig(FIG / "roc_all.png"); plt.close(fig)


def class_dist(X_train, y_train):
    Xfit, _, yfit, _ = make_val_split(X_train, y_train)
    before = np.bincount(yfit)
    _, y_smote, _ = resample(Xfit, yfit, "smote")
    _, y_rus, _ = resample(Xfit, yfit, "rus")
    labels = ["asli (fit)", "SMOTE", "RUS"]
    yes = [before[1], int(y_smote.sum()), int(y_rus.sum())]
    no = [before[0], len(y_smote) - yes[1], len(y_rus) - yes[2]]
    x = np.arange(3)
    fig, ax = plt.subplots(figsize=(4.6, 3.2))
    ax.bar(x, no, label="no", color="#8ab4f8")
    ax.bar(x, yes, bottom=no, label="yes", color="#e8710a")
    for i in range(3):
        ax.text(i, no[i] + yes[i], f"{no[i] + yes[i]:,}".replace(",", "."), ha="center", va="bottom", fontsize=8)
        ax.text(i, no[i] / 2, f"{no[i]:,}".replace(",", "."), ha="center", va="center", fontsize=7)
        ax.text(i, no[i] + yes[i] / 2, f"{yes[i]:,}".replace(",", "."), ha="center", va="center",
                fontsize=7, color="white")
    ax.set_xticks(x, labels); ax.set_ylabel("jumlah baris")
    ax.set_title("Distribusi kelas sebelum dan sesudah resampling")
    ax.legend()
    fig.tight_layout(); fig.savefig(FIG / "class_dist_before_after.png"); plt.close(fig)


def architecture():
    layers = [
        ("Input", "47 × 1"),
        ("Conv1D 64, kernel 3", "47 × 64"),
        ("BatchNorm → MaxPool 2", "23 × 64"),
        ("Conv1D 128, kernel 3", "23 × 128"),
        ("BatchNorm → MaxPool 2", "11 × 128"),
        ("Dropout 0,3 → Flatten", "1.408"),
        ("Dense 64 + Dropout", "64"),
        ("Dense 1, sigmoid", "1 (prob. yes)"),
    ]
    fig, ax = plt.subplots(figsize=(4.6, 5.4))
    ax.axis("off")
    for i, (name, shape) in enumerate(layers):
        y = len(layers) - i
        ax.add_patch(plt.Rectangle((0.12, y - 0.34), 0.76, 0.62, fc="#e8f0fe", ec="#3c6fd1"))
        ax.text(0.5, y - 0.03, name, ha="center", va="center", fontsize=8.5)
        ax.text(0.5, y - 0.26, shape, ha="center", va="center", fontsize=7.5, color="#555")
        if i < len(layers) - 1:
            ax.annotate("", xy=(0.5, y - 0.52), xytext=(0.5, y - 0.35),
                        arrowprops=dict(arrowstyle="->", color="#333"))
    ax.set_xlim(0, 1); ax.set_ylim(0.4, len(layers) + 0.6)
    ax.set_title("Arsitektur 1D-CNN (src/model.py)")
    fig.tight_layout(); fig.savefig(FIG / "arsitektur.png"); plt.close(fig)


def bars():
    df = pd.read_csv(ART / "results.csv").set_index("skenario").loc[ORDER]
    x = np.arange(len(ORDER))
    fig, ax = plt.subplots(figsize=(5.2, 3.2))
    ax.bar(x - 0.2, df["recall"], 0.4, label="recall", color="#e8710a")
    ax.bar(x + 0.2, df["auc"], 0.4, label="AUC", color="#3c6fd1")
    ax.set_xticks(x, ORDER); ax.set_ylim(0, 1)
    ax.set_title("Recall dan AUC per skenario"); ax.legend(fontsize=7)
    fig.tight_layout(); fig.savefig(FIG / "bar_metrics.png"); plt.close(fig)

    fig, ax = plt.subplots(figsize=(5.2, 3.2))
    ax.bar(x - 0.2, df["train_time_s"], 0.4, label="training", color="#34a853")
    ax.bar(x + 0.2, df["test_time_s"], 0.4, label="testing", color="#ea4335")
    ax.set_xticks(x, ORDER); ax.set_ylabel("detik")
    ax.set_title("Waktu training dan testing per skenario (satu sesi)")
    ax.legend(fontsize=7)
    fig.tight_layout(); fig.savefig(FIG / "bar_time.png"); plt.close(fig)


def main():
    X_train, X_test, y_train, y_test = load_test()
    curves()
    roc_all(X_test, y_test)
    class_dist(X_train, y_train)
    architecture()
    bars()
    shutil.copyfile(ART / "S1" / "confusion_matrix.png", FIG / "cm_best.png")
    print("grafik ditulis ke", FIG)


if __name__ == "__main__":
    main()
