import time
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from sklearn.metrics import (
    accuracy_score,
    confusion_matrix,
    f1_score,
    precision_score,
    recall_score,
    roc_auc_score,
    roc_curve,
)

from src.config import PREDICT_BATCH, THRESHOLD


def evaluate(model, Xte, yte, threshold=THRESHOLD):
    """Prediksi sekali, hitung metrik kelas 1 (pos_label=1, zero_division=0).
    AUC dari probabilitas, bukan label. test_time_s hanya di sekitar predict."""
    X = Xte[..., None] if np.ndim(Xte) == 2 else Xte
    t0 = time.perf_counter()
    proba = model.predict(X, batch_size=PREDICT_BATCH, verbose=0).ravel()
    test_time_s = time.perf_counter() - t0

    pred = (proba >= threshold).astype(int)
    fpr, tpr, _ = roc_curve(yte, proba)
    return {
        "accuracy": float(accuracy_score(yte, pred)),
        "precision": float(precision_score(yte, pred, pos_label=1, zero_division=0)),
        "recall": float(recall_score(yte, pred, pos_label=1, zero_division=0)),
        "f1": float(f1_score(yte, pred, pos_label=1, zero_division=0)),
        "auc": float(roc_auc_score(yte, proba)),
        "test_time_s": float(test_time_s),
        "confusion_matrix": confusion_matrix(yte, pred),
        "fpr": fpr,
        "tpr": tpr,
        "proba": proba,
    }


def save_eval_plots(metrics, out_dir, name):
    """Simpan roc.png dan confusion_matrix.png. Array tidak ikut ditulis ke JSON."""
    out = Path(out_dir)
    out.mkdir(parents=True, exist_ok=True)

    fig, ax = plt.subplots(figsize=(5, 4))
    ax.plot(metrics["fpr"], metrics["tpr"], label=f"AUC = {metrics['auc']:.4f}")
    ax.plot([0, 1], [0, 1], linestyle=":", color="gray")
    ax.set_xlabel("False Positive Rate")
    ax.set_ylabel("True Positive Rate")
    ax.set_title(f"ROC — {name}")
    ax.legend()
    fig.tight_layout()
    fig.savefig(out / "roc.png", dpi=150)
    plt.close(fig)

    cm = metrics["confusion_matrix"]
    fig, ax = plt.subplots(figsize=(4, 3.5))
    im = ax.imshow(cm, cmap="Blues")
    for i in range(cm.shape[0]):
        for j in range(cm.shape[1]):
            ax.text(j, i, f"{cm[i, j]:,}", ha="center", va="center")
    ax.set_xticks([0, 1], ["no", "yes"])
    ax.set_yticks([0, 1], ["no", "yes"])
    ax.set_xlabel("Prediksi")
    ax.set_ylabel("Aktual")
    ax.set_title(f"Confusion matrix — {name}")
    fig.colorbar(im, ax=ax)
    fig.tight_layout()
    fig.savefig(out / "confusion_matrix.png", dpi=150)
    plt.close(fig)
