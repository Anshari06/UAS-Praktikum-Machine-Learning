import numpy as np
import pytest

from src.evaluate import evaluate, save_eval_plots


class DummyModel:
    """Model palsu: skor = fitur pertama (sudah diskalakan), supaya metrik bisa dihitung pasti."""

    def predict(self, X, batch_size=None, verbose=0):
        return X[:, 0:1]


def test_evaluate_metrics_exact():
    Xte = np.array([[0.1], [0.9], [0.2], [0.8]], dtype="float32")
    yte = np.array([0, 1, 0, 1])

    m = evaluate(DummyModel(), Xte, yte, threshold=0.5)
    assert m["accuracy"] == 1.0
    assert m["precision"] == 1.0
    assert m["recall"] == 1.0
    assert m["f1"] == 1.0
    assert m["auc"] == 1.0
    assert m["test_time_s"] >= 0
    assert m["confusion_matrix"].tolist() == [[2, 0], [0, 2]]


def test_evaluate_all_negative_predictions_no_zero_division():
    Xte = np.array([[0.1], [0.2]], dtype="float32")
    yte = np.array([0, 1])

    m = evaluate(DummyModel(), Xte, yte, threshold=0.5)
    assert m["recall"] == 0.0
    assert m["precision"] == 0.0
    assert m["f1"] == 0.0
    assert np.isnan(m["auc"]) or 0 <= m["auc"] <= 1


def test_evaluate_accepts_3d_input():
    Xte = np.array([[0.1], [0.9]], dtype="float32")[..., None]
    m = evaluate(DummyModel(), Xte, np.array([0, 1]), threshold=0.5)
    assert m["accuracy"] == 1.0


def test_save_eval_plots(tmp_path):
    Xte = np.array([[0.1], [0.9], [0.2], [0.8]], dtype="float32")
    m = evaluate(DummyModel(), Xte, np.array([0, 1, 0, 1]))
    save_eval_plots(m, tmp_path, "S1")
    assert (tmp_path / "roc.png").exists()
    assert (tmp_path / "confusion_matrix.png").exists()
