"""Redraw the figures used in the report from curves that have already been saved."""

import math
import shutil
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from housing.result_files import load_json
from housing.plots import plot_curve_grid, plot_learning_rates, plot_lr_low_vs_high, plot_overlay, plot_train_val_overlay

root = Path(__file__).resolve().parents[1]
task1 = root / "outputs" / "results" / "task1"
task2 = root / "outputs" / "results" / "task2"
fig1 = root / "outputs" / "figures" / "task1"
fig2 = root / "outputs" / "figures" / "task2"
report = root / "report" / "figures"


def fold0(tag):
    doc = load_json(task2 / f"{tag}.json")
    return next(item for item in doc["folds"] if item["fold"] == 0)


def later_ylim(curves, key, start, pad=0.12):
    """Range of one curve after ``start``, with a small margin."""
    values = []
    for _, hist in curves:
        for value in hist[key][start:]:
            if value is not None and math.isfinite(value):
                values.append(value)
    low, high = min(values), max(values)
    span = high - low
    return low - pad * span, high + pad * span


def main():
    baseline = fold0("a2_baseline")
    plot_curve_grid(
        [("baseline", baseline["train_mae"], baseline["val_mae"])],
        fig2 / "a2_baseline.png",
        "Task 2A.2: full attention (fold 0)",
    )
    a1_runs = load_json(task1 / "a1.json")["runs"]
    plot_curve_grid(
        [(f"lr {run['lr']:g}", run["train_mae"], run["val_mae"]) for run in a1_runs],
        fig1 / "1a1_learning_rate_grid.png",
        "Task 1A.1: learning rates (fold 0, MSE)",
    )
    plot_learning_rates(a1_runs, fig1 / "1a1_learning_rate.png")
    plot_lr_low_vs_high(a1_runs, fig1 / "1a1_lr_low_vs_high.png")

    dropout = [
        ("none", fold0("a2_baseline")),
        ("hidden 0.1", fold0("a3_hidden_0.1")),
        ("hidden 0.5", fold0("a3_hidden_0.5")),
        ("projection 0.1", fold0("a3_proj_0.1")),
        ("attention 0.1", fold0("a3_attn_0.1")),
    ]
    plot_overlay(
        [(name, hist) for name, hist in dropout],
        fig2 / "2a3_dropout_val.png",
        "Task 2A.3, fold 0, validation MAE",
    )

    lora = [
        ("no regularisation", fold0("a2_baseline")),
        ("LoRA", fold0("a4_lora")),
        ("LoRA + projection 0.1", fold0("a4_lora_proj")),
    ]
    plot_train_val_overlay(
        lora,
        fig2 / "2a4_lora_train_val.png",
        "Task 2A.4, fold 0",
    )

    # The transferred runs start above one million dollars. From epoch 20 the
    # axis shows the split the text discusses: training keeps falling, validation does not.
    transfer = [
        ("from scratch", fold0("a2_baseline")),
        ("1990 weights", fold0("b1_transfer")),
        ("LoRA", fold0("a4_lora")),
        ("1990 weights + LoRA", fold0("b2_transfer_lora")),
    ]
    start = 20
    plot_train_val_overlay(
        transfer,
        fig2 / "2b_transfer_val.png",
        "Task 2B, fold 0",
        start=start,
        ylim={
            "train_mae": later_ylim(transfer, "train_mae", start),
            "val_mae": later_ylim(transfer, "val_mae", start),
        },
    )

    report.mkdir(parents=True, exist_ok=True)
    copies = [
        fig1 / "1a1_learning_rate_grid.png",
        fig1 / "1a1_learning_rate.png",
        fig1 / "1a1_lr_low_vs_high.png",
        fig1 / "1a2_dropout.png",
        fig1 / "1a4_mse_vs_mae.png",
        fig1 / "1b2_finetune.png",
        fig2 / "a2_baseline.png",
        fig2 / "2a3_dropout_val.png",
        fig2 / "2a4_lora_train_val.png",
        fig2 / "2b_transfer_val.png",
        fig2 / "2c_cv.png",
        fig2 / "2d_ablation.png",
    ]
    for path in copies:
        shutil.copyfile(path, report / path.name)
        print(path.name)


if __name__ == "__main__":
    main()
