SEED = 42
DATA_PATH = "data/bank-full.csv"
TARGET = "y"
DROP_COLS = ["duration"]
BINARY_COLS = ["default", "housing", "loan"]
ONEHOT_COLS = ["job", "marital", "education", "contact", "month", "poutcome"]
NUMERIC_COLS = ["age", "balance", "day", "campaign", "pdays", "previous"]
TEST_SIZE = 0.2
VAL_SIZE = 0.1
PCA_VARIANCE = 0.95
THRESHOLD = 0.5
PREDICT_BATCH = 256

# Dikunci dari tuning S1 (artifacts/tuning.csv, val_auc 0.8230). Jangan diubah tanpa rerun.
PARAMS = {"lr": 5e-4, "batch_size": 32, "dropout": 0.3, "epochs": 50, "patience": 7}

TUNING_GRID = {
    "lr": [1e-3, 5e-4],
    "batch_size": [32, 64],
    "dropout": [0.3, 0.5],
}
