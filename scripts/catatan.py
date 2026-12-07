"""Generate tabel markdown untuk report/catatan_hasil.md dari artifacts/results.csv.

Pakai setelah Run F1 selesai:  python scripts/catatan.py
Output disalin apa adanya ke §8.1, §8.2, §8.3, §10 catatan_hasil.md.
"""
import json
from pathlib import Path

import pandas as pd

RESULTS = Path("artifacts/results.csv")
META = Path("artifacts/meta.json")
TUNING = Path("artifacts/tuning.csv")
DELTA_COLS = ["auc", "recall", "accuracy", "train_time_s", "test_time_s"]


def to_md(d, digits=4):
    cols = list(d.columns)
    lines = ["| " + " | ".join(cols) + " |", "|" + "---|" * len(cols)]
    for _, row in d.iterrows():
        cells = []
        for v in row:
            if isinstance(v, float):
                cells.append(f"{v:.{digits}f}")
            else:
                cells.append(str(v))
        lines.append("| " + " | ".join(cells) + " |")
    return "\n".join(lines)


def main():
    if not RESULTS.exists():
        print("artifacts/results.csv belum ada — jalankan Run F1 (T7) dulu.")
        return

    df = pd.read_csv(RESULTS)
    print("## 8.1 Tabel utama\n")
    print(to_md(df))

    print("\n## 8.2 Selisih terhadap S1\n")
    base = df[df["skenario"] == "S1"].iloc[0]
    delta = df[["skenario"]].copy()
    for col in DELTA_COLS:
        delta["d" + col] = (df[col] - base[col]).round(4)
    print(to_md(delta))

    print("\n## 8.3 Pemeriksaan keabsahan\n")
    checks = {
        "n_test identik di S1-S6": df["n_test"].nunique() == 1,
        "n_val sama di S1-S6": df["n_val"].nunique() == 1,
        "n_fit naik di S3/S5": all(
            df.loc[df.skenario == s, "n_fit"].iloc[0] > df.loc[df.skenario == "S1", "n_fit"].iloc[0]
            for s in ["S3", "S5"]
        ),
        "n_fit turun di S4/S6": all(
            df.loc[df.skenario == s, "n_fit"].iloc[0] < df.loc[df.skenario == "S1", "n_fit"].iloc[0]
            for s in ["S4", "S6"]
        ),
        "ada skenario akurasi > 0.85": bool((df["accuracy"] > 0.85).any()),
        "epochs_run tidak selalu 1 atau 50": not df["epochs_run"].isin([1, 50]).all(),
    }
    for name, ok in checks.items():
        print(f"- [{'x' if ok else ' '}] {name}")

    print("\n## 10. Peringkat model terbaik (AUC -> recall -> test_time)\n")
    rank = df.sort_values(["auc", "recall", "test_time_s"], ascending=[False, False, True])
    best_auc = rank["auc"].iloc[0]
    out = rank[["skenario", "auc", "recall", "test_time_s"]].copy()
    out.insert(0, "peringkat", range(1, len(out) + 1))
    out["selisih_auc"] = (best_auc - out["auc"]).round(4)
    print(to_md(out, digits=4))
    print(f"\nTerpilih (AUC tertinggi): **{rank['skenario'].iloc[0]}**")

    if TUNING.exists():
        print("\n## 7. Tabel tuning\n")
        print(to_md(pd.read_csv(TUNING)))

    if META.exists():
        print("\n## 1. Meta\n")
        print("```json")
        print(json.dumps(json.loads(META.read_text(encoding="utf-8")), indent=2, ensure_ascii=False))
        print("```")


if __name__ == "__main__":
    main()
