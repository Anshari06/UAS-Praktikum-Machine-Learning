import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from src.preprocess import (
    encode_and_split,
    load_data,
    make_val_split,
    resample,
    scale_and_reduce,
)

RESULTS_CSV = Path("artifacts/results.csv")


@pytest.fixture(scope="module")
def data():
    X_train, X_test, y_train, y_test = encode_and_split(load_data())
    return X_train, X_test, y_train, y_test


def test_split_sizes_and_stratify(data):
    X_train, X_test, y_train, y_test = data
    assert len(X_train) == 36168
    assert len(X_test) == 9043
    assert abs(y_train.mean() - 0.117) < 0.005
    assert abs(y_test.mean() - 0.117) < 0.005


def test_no_index_overlap(data):
    X_train, X_test, _, _ = data
    assert set(X_train.index).isdisjoint(X_test.index)


def test_scaler_fit_on_train_only(data):
    X_train, X_test, _, _ = data
    _, _, scaler, _, _ = scale_and_reduce(X_train, X_test, use_pca=False)
    assert np.allclose(scaler.data_min_, X_train.min().values)
    assert np.allclose(scaler.data_max_, X_train.max().values)


def test_pca_fit_on_train_only(data):
    X_train, X_test, _, _ = data
    _, _, _, pca, info = scale_and_reduce(X_train, X_test, use_pca=True)
    assert pca.n_features_in_ == X_train.shape[1]
    assert pca.n_components_ <= pca.n_features_in_
    assert info["n_features_out"] == pca.n_components_


def test_val_is_not_resampled(data):
    X_train, X_test, y_train, _ = data
    Xtr, _, _, _, _ = scale_and_reduce(X_train, X_test, use_pca=False)
    _, _, _, yval = make_val_split(Xtr, y_train)
    assert len(yval) == round(len(y_train) * 0.1)
    assert abs(yval.mean() - y_train.mean()) < 0.01


def test_resample_only_changes_fit(data):
    X_train, X_test, y_train, _ = data
    Xtr, Xte, _, _, _ = scale_and_reduce(X_train, X_test, use_pca=False)
    Xfit, _, yfit, _ = make_val_split(Xtr, y_train)

    Xs, ys, _ = resample(Xfit, yfit, "smote")
    assert len(Xs) > len(Xfit)
    assert abs(ys.mean() - 0.5) < 0.001

    Xr, yr, _ = resample(Xfit, yfit, "rus")
    assert len(Xr) < len(Xfit)
    assert abs(yr.mean() - 0.5) < 0.001

    assert Xte.shape == X_test.shape


def test_no_nan_and_dtype(data):
    X_train, _, _, _ = data
    assert not X_train.isna().any().any()
    assert (X_train.dtypes == "float32").all()


def test_feature_count(data):
    X_train, _, _, _ = data
    assert X_train.shape[1] == 47
    assert "duration" not in X_train.columns


def test_columns_json_matches(data):
    X_train, _, _, _ = data
    with open("artifacts/columns.json", encoding="utf-8") as f:
        assert json.load(f) == list(X_train.columns)


def test_test_size_identical_across_scenarios():
    if not RESULTS_CSV.exists():
        pytest.skip("results.csv belum ada (baru dibuat di T7)")
    assert pd.read_csv(RESULTS_CSV)["n_test"].nunique() == 1
