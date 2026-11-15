"""Compare L1 dropout CV at 2000 and 4000 epochs, without using the test set.

Run with the course environment: python scripts/check_a4_budget.py.
Single-thread CPU arithmetic can differ slightly from the original multithread runs.
This saves a separate diagnostic file and does not change the official selection.
"""

import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

import numpy as np
import torch

from housing.data import iter_folds, load_train
from housing.training import train_fold


def main():
    torch.set_num_threads(1)
    device = torch.device("cpu")
    original = json.loads((ROOT / "outputs/results/task1/a4.json").read_text())
    destination = ROOT / "outputs/results/diagnostics/a4_budget_check.json"
    destination.parent.mkdir(parents=True, exist_ok=True)
    df = load_train()
    rows = []
    for dropout in [0, 0.1, 0.2, 0.5, 0.9]:
        folds = []
        for fold, train_df, val_df in iter_folds(df):
            print(f"Diagnostic dropout={dropout} fold={fold}", flush=True)
            _, _, history = train_fold(
                train_df, val_df,
                {"kind": "mlp", "dropout": dropout, "transfer": False},
                1e-4, 4000, "mae", None, device, 0,
            )
            fold_row = {"fold": fold}
            for epoch in (2000, 4000):
                fold_row[f"val_{epoch}"] = history["val_mae"][epoch]
                fold_row[f"train_{epoch}"] = history["train_mae"][epoch]
            folds.append(fold_row)
        previous = next(r for r in original["rows"] if r["dropout"] == dropout)
        row = {"dropout": dropout, "folds": folds, "original_mean": previous["cv_mean"]}
        for epoch in (2000, 4000):
            values = [f[f"val_{epoch}"] for f in folds]
            row[f"mean_{epoch}"] = float(np.mean(values))
            row[f"std_{epoch}"] = float(np.std(values, ddof=1))
        rows.append(row)
        destination.write_text(json.dumps({
            "seed": 0, "lr": 1e-4, "loss": "mae", "epochs": 4000,
            "torch_threads": 1, "device": "cpu", "rows": rows,
        }, indent=2) + "\n")
        print(f"CV dropout={dropout}: {row['mean_2000']:.0f} -> {row['mean_4000']:.0f}", flush=True)


if __name__ == "__main__":
    main()
