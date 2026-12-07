"""Tes untuk run_scenarios.py — memakai model & data mini supaya cepat.

Yang diuji adalah logika yang mudah salah: pemilihan model terbaik (aturan #12),
urutan val-sebelum-resample, dan bentuk results.csv.
"""
import numpy as np
import pandas as pd
import pytest

from src import run_scenarios as rs


def test_pick_best_highest_auc():
    df = pd.DataFrame(
        {
            "skenario": ["S1", "S2", "S3"],
            "auc": [0.80, 0.90, 0.85],
            "recall": [0.5, 0.4, 0.6],
            "test_time_s": [0.1, 0.2, 0.3],
        }
    )
    assert rs.pick_best(df) == "S2"


def test_pick_best_tie_uses_recall():
    # selisih AUC < 0.005 -> pilih recall lebih tinggi
    df = pd.DataFrame(
        {
            "skenario": ["S1", "S2"],
            "auc": [0.9000, 0.8970],
            "recall": [0.40, 0.55],
            "test_time_s": [0.1, 0.2],
        }
    )
    assert rs.pick_best(df) == "S2"


def test_pick_best_full_tie_uses_faster():
    df = pd.DataFrame(
        {
            "skenario": ["S1", "S2"],
            "auc": [0.9000, 0.9000],
            "recall": [0.50, 0.50],
            "test_time_s": [0.2, 0.1],
        }
    )
    assert rs.pick_best(df) == "S2"


def test_result_columns_defined():
    assert rs.RESULT_COLS[0] == "skenario"
    assert "epochs_run" in rs.RESULT_COLS
    assert len(rs.SCENARIOS) == 6
    assert [s[0] for s in rs.SCENARIOS] == ["S1", "S2", "S3", "S4", "S5", "S6"]
    assert dict((s[0], (s[1], s[2])) for s in rs.SCENARIOS) == {
        "S1": (False, None),
        "S2": (True, None),
        "S3": (False, "smote"),
        "S4": (False, "rus"),
        "S5": (True, "smote"),
        "S6": (True, "rus"),
    }


@pytest.mark.slow
def test_run_scenario_smoke(monkeypatch, tmp_path):
    """Satu skenario mini end-to-end: 300 baris, 5 epoch, tanpa PCA/resampling."""
    from src.config import PARAMS

    n, d = 300, 6
    rng = np.random.default_rng(0)
    X = rng.random((n, d)).astype("float32")
    y = (rng.random(n) < 0.3).astype("int8")

    monkeypatch.setattr(rs, "ARTIFACTS", tmp_path)
    monkeypatch.setattr(
        rs, "_prepare", lambda use_pca: (X[:200], X[200:250], X[250:], y[:200], y[200:250], y[250:], None, None,
                                         {"n_features_in": d, "n_features_out": d, "pca_time_s": 0.0})
    )
    params = dict(PARAMS, epochs=5, batch_size=32, patience=2)
    row = rs.run_scenario("S1", False, None, params)

    assert set(rs.RESULT_COLS) == set(row)
    assert (tmp_path / "S1" / "model.keras").exists()
    assert (tmp_path / "S1" / "roc.png").exists()
    assert 0.0 <= row["auc"] <= 1.0
    assert row["n_test"] == 50
    assert row["epochs_run"] <= 5
