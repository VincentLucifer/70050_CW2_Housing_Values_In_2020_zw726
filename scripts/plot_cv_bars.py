"""Bar charts for Task 2C and the ablation, using the cross-validation numbers already obtained."""

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from housing.plots import plot_bars

root = Path(__file__).resolve().parents[1]
out = root / "figures" / "task2"
plot_bars(
    ["LoRA", "no LoRA", "MLP"],
    [163664.94, 194241.76, 158235.22],
    [15480.41, 11585.89, 12220.79],
    out / "2d_ablation.png",
    "Task 2D, five-fold CV",
)
plot_bars(
    ["LoRA", "price Fourier", "layer norm"],
    [163664.94, 176670.09, 175373.26],
    [15480.41, 10407.27, 16800.25],
    out / "2c_cv.png",
    "Task 2C, five-fold CV",
)
