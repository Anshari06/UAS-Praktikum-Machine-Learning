"""Ablation `duration`: S1 tanpa vs dengan `duration`. BUKAN bagian Run F1.

Jalankan: python scripts/ablation_duration.py
Output:   artifacts/ablation_duration.csv

Kenapa chdir ke folder sementara: encode_and_split() menulis artifacts/columns.json
dan categories.json. Tanpa chdir, run 48 fitur akan menimpa columns.json 47 fitur
yang dipakai UI. DATA_PATH di-resolve absolut sebelum chdir.
"""
import os
import sys
import tempfile
from pathlib import Path

import pandas as pd

sys.path.insert(0, ".")
from src import preprocess
from src.config import DATA_PATH, NUMERIC_COLS, PARAMS
from src.evaluate import evaluate
from src.model import build_cnn
from src.run_scenarios import _fit, set_seed

OUT = Path("artifacts/ablation_duration.csv").resolve()
DATA = Path(DATA_PATH).resolve()


def run(label, with_duration):
    start_dir = os.getcwd()
    os.chdir(tempfile.mkdtemp(prefix="ablation_"))
    try:
        preprocess.NUMERIC_COLS = NUMERIC_COLS + (["duration"] if with_duration else [])
        df = preprocess.load_data(str(DATA), drop_duration=not with_duration)
        X_train, X_test, y_train, y_test = preprocess.encode_and_split(df)
        Xtr, Xte, _, _, info = preprocess.scale_and_reduce(X_train, X_test, False)
        Xfit, Xval, yfit, yval = preprocess.make_val_split(Xtr, y_train)

        set_seed()
        model = build_cnn(Xfit.shape[1], lr=PARAMS["lr"], dropout=PARAMS["dropout"])
        history, train_time_s = _fit(model, Xfit, Xval, yfit, yval, PARAMS)
        metrics = evaluate(model, Xte, y_test)
    finally:
        os.chdir(start_dir)

    row = {
        "konfigurasi": label,
        "n_fitur": info["n_features_in"],
        "accuracy": metrics["accuracy"],
        "precision": metrics["precision"],
        "recall": metrics["recall"],
        "f1": metrics["f1"],
        "auc": metrics["auc"],
        "train_time_s": train_time_s,
        "test_time_s": metrics["test_time_s"],
        "epochs_run": len(history.history["loss"]),
    }
    print(f"[{label}] acc={row['accuracy']:.4f} recall={row['recall']:.4f} "
          f"auc={row['auc']:.4f} epochs={row['epochs_run']}", flush=True)
    return row


def main():
    rows = [
        run("tanpa duration", False),
        run("dengan duration", True),
    ]
    OUT.parent.mkdir(exist_ok=True)
    pd.DataFrame(rows).to_csv(OUT, index=False)
    print(f"ditulis: {OUT}", flush=True)
    print(pd.DataFrame(rows).to_string(index=False), flush=True)


if __name__ == "__main__":
    main()
