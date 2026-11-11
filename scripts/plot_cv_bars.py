"""Draw the Task 2C and Task 2D bar charts from the saved cross-validation numbers."""

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from housing.plots import plot_bars
from housing.result_files import load_json

root = Path(__file__).resolve().parents[1]
out = root / "outputs" / "figures" / "task2"


def cv(name):
    doc = load_json(root / "outputs" / "results" / "task2" / f"{name}.json")
    return doc["cv_mean"], doc["cv_std"]


lora_mean, lora_std = cv("cv_lora")
attn_mean, attn_std = cv("cv_attn")
four_mean, four_std = cv("cv_lora_fourier")
ln_mean, ln_std = cv("cv_lora_ln")
mlp = load_json(root / "outputs" / "results" / "task1" / "selection.json")
plot_bars(
    ["LoRA", "no LoRA", "MLP"],
    [lora_mean, attn_mean, mlp["cv_mean"]],
    [lora_std, attn_std, mlp["cv_std"]],
    out / "2d_ablation.png",
    "Task 2D, five-fold CV",
)
plot_bars(
    ["LoRA", "price Fourier", "layer norm"],
    [lora_mean, four_mean, ln_mean],
    [lora_std, four_std, ln_std],
    out / "2c_cv.png",
    "Task 2C, five-fold CV",
)
