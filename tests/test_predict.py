"""Tes jalur inferensi UI: bentuk matriks fitur dan aturan threshold."""
import json

from src.config import BINARY_COLS, NUMERIC_COLS, ONEHOT_COLS
from src.predict import raw_to_matrix, to_label

RAW = {
    "age": 40, "balance": 500, "day": 15, "campaign": 2, "pdays": -1, "previous": 0,
    "default": "no", "housing": "yes", "loan": "no",
    "job": "admin.", "marital": "married", "education": "university.degree",
    "contact": "cellular", "month": "may", "poutcome": "unknown",
}


def test_matrix_matches_columns_json():
    columns = json.load(open("artifacts/columns.json", encoding="utf-8"))
    X = raw_to_matrix(RAW, columns)
    assert list(X.columns) == columns
    assert X.shape == (1, 47)
    assert "duration" not in X.columns
    assert X.notna().all().all()


def test_unknown_category_becomes_zero():
    columns = json.load(open("artifacts/columns.json", encoding="utf-8"))
    raw = dict(RAW, job="tidak-ada-di-data")
    X = raw_to_matrix(raw, columns)
    assert X.filter(like="job_").to_numpy().sum() == 0
    assert X.shape == (1, 47)


def test_binary_and_numeric_values():
    columns = json.load(open("artifacts/columns.json", encoding="utf-8"))
    X = raw_to_matrix(RAW, columns)
    for col in NUMERIC_COLS:
        assert X[col].iloc[0] == RAW[col]
    for col in BINARY_COLS:
        assert X[col].iloc[0] == (1.0 if RAW[col] == "yes" else 0.0)
    assert len(ONEHOT_COLS) == 6
    assert (X.dtypes == "float32").all()


def test_label_threshold():
    assert to_label(0.5) == "yes"
    assert to_label(0.4999) == "no"
