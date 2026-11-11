"""Redraw the MSE versus MAE bar chart from the saved cross-validation tables."""

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from housing.result_files import load_json
from housing.plots import plot_grouped_bars

root = Path(__file__).resolve().parents[1]
a3 = load_json(root / "outputs" / "results" / "task1" / "a3.json")
a4 = load_json(root / "outputs" / "results" / "task1" / "a4.json")
plot_grouped_bars(
    [f"{row['dropout']:g}" for row in a4["rows"]],
    [
        ("MSE", [row["cv_mean"] for row in a3["rows"]], [row["cv_std"] for row in a3["rows"]]),
        ("MAE", [row["cv_mean"] for row in a4["rows"]], [row["cv_std"] for row in a4["rows"]]),
    ],
    root / "outputs" / "figures" / "task1" / "1a4_mse_vs_mae.png",
    "Task 1A.3-A4, five-fold CV",
)
