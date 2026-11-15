"""Draw the training curves and bar charts, and save each figure as png and pdf."""

import math
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np


def savefig(fig, path):
    """Save the figure and close it, so a long run does not keep every plot in memory."""
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(path, dpi=140, bbox_inches="tight")
    pdf = path.with_suffix(".pdf")
    fig.savefig(pdf, bbox_inches="tight")
    plt.close(fig)


def _series(values):
    """Turn nulls and infinities into gaps, so one diverging learning rate does not flatten the other panels."""
    if not values:
        return np.array([])
    out = []
    for value in values:
        if value is None or not math.isfinite(value):
            out.append(np.nan)
        else:
            out.append(value)
    return np.asarray(out, dtype=float)


def _dollars(ax):
    """Label the vertical axis in dollars, with thousands separators."""
    ax.ticklabel_format(axis="y", style="plain", useOffset=False)
    ax.yaxis.set_major_formatter(
        matplotlib.ticker.FuncFormatter(lambda v, _p: f"{v:,.0f}")
    )


def plot_curve_grid(panels, path, title):
    """One small panel per setting, with training and validation on the same axes."""
    n = len(panels)
    cols = 3 if n > 1 else 1
    rows = int(math.ceil(n / cols))
    fig, axes = plt.subplots(rows, cols, figsize=(4.0 * cols, 3.1 * rows), squeeze=False)
    for i, (name, train, val) in enumerate(panels):
        ax = axes[i // cols][i % cols]
        ax.plot(_series(train), color="C0", label="train")
        ax.plot(_series(val), color="C1", label="validation")
        ax.set_title(title if n == 1 else name)
        ax.set_xlabel("epoch")
        ax.set_ylabel("MAE (dollars)")
        ax.legend(frameon=False)
        _dollars(ax)
    for j in range(n, rows * cols):
        axes[j // cols][j % cols].axis("off")
    if n > 1:
        fig.suptitle(title)
    fig.tight_layout()
    savefig(fig, path)


def plot_pair(left, right, left_name, right_name, path, title):
    """Two panels: training MAE on the left, validation MAE on the right. Used for the fine-tuning comparison."""
    fig, axes = plt.subplots(1, 2, figsize=(8.6, 3.6), sharex=True)
    for ax, key, ylabel in (
        (axes[0], "train_mae", "train MAE (dollars)"),
        (axes[1], "val_mae", "validation MAE (dollars)"),
    ):
        ax.plot(_series(left[key]), color="C0", label=left_name)
        ax.plot(_series(right[key]), color="C1", label=right_name)
        ax.set_xlabel("epoch")
        ax.set_ylabel(ylabel)
        ax.legend(frameon=False)
        _dollars(ax)
    fig.suptitle(title)
    fig.tight_layout()
    savefig(fig, path)


def plot_overlay(histories, path, title, key="val_mae"):
    """Several curves on one set of axes, for comparing dropout or LoRA."""
    fig, ax = plt.subplots(figsize=(6.4, 4.0))
    for name, hist in histories:
        ax.plot(_series(hist[key]), label=name)
    ax.set_xlabel("epoch")
    ax.set_ylabel("validation MAE (dollars)" if key == "val_mae" else "train MAE (dollars)")
    ax.set_title(title)
    ax.legend(frameon=False)
    _dollars(ax)
    fig.tight_layout()
    savefig(fig, path)


def _lr_label(lr):
    """Print a learning rate as a power of ten when it is one."""
    if lr >= 0.1:
        return f"{lr:g}"
    exponent = int(round(math.log10(lr)))
    return rf"$10^{{{exponent}}}$"


def _run_by_lr(runs, lr):
    """Return the saved run whose learning rate equals ``lr``."""
    for run in runs:
        if run["lr"] == lr:
            return run
    raise KeyError(f"no run with learning rate {lr}")


def plot_lr_low_vs_high(runs, path):
    """One panel for the lowest rate, one for the highest, each on its own scale.

    The low rate shows a slow decline over 2000 epochs. The high rate shows the
    blow-up that a shared axis would crush into a flat line next to the others.
    """
    low = min(runs, key=lambda run: run["lr"])
    high = max(runs, key=lambda run: run["lr"])
    fig, axes = plt.subplots(1, 2, figsize=(9.2, 3.6))
    for ax, run, note in (
        (axes[0], low, "too low"),
        (axes[1], high, "too high"),
    ):
        ax.plot(_series(run["train_mae"]), color="C0", label="train")
        ax.plot(_series(run["val_mae"]), color="C1", label="validation")
        ax.set_title(f"{_lr_label(run['lr'])} ({note})")
        ax.set_xlabel("epoch")
        ax.set_ylabel("MAE (dollars)")
        ax.legend(frameon=False)
        _dollars(ax)
    fig.suptitle("Task 1A.1, fold 0, MSE: lowest vs highest learning rate")
    fig.tight_layout()
    savefig(fig, path)


def plot_learning_rates(runs, path):
    """Three separate panels: too low, the chosen rate, and too high.

    Each panel has its own vertical scale, so the slow decline at $10^{-5}$ and
    the divergence at learning rate 1 are both readable. The middle rates are
    kept in a1.json and in the six-panel grid figure.
    """
    low = _run_by_lr(runs, 1e-5)
    mid = _run_by_lr(runs, 1e-4)
    high = _run_by_lr(runs, 1.0)
    fig, axes = plt.subplots(1, 3, figsize=(11.0, 3.5))
    for ax, run, title in (
        (axes[0], low, r"$10^{-5}$ (too low)"),
        (axes[1], mid, r"$10^{-4}$ (chosen)"),
        (axes[2], high, r"$1$ (too high)"),
    ):
        ax.plot(_series(run["train_mae"]), color="C0", label="train")
        ax.plot(_series(run["val_mae"]), color="C1", label="validation")
        ax.set_title(title)
        ax.set_xlabel("epoch")
        ax.set_ylabel("MAE (dollars)")
        ax.legend(frameon=False, fontsize=8)
        _dollars(ax)
    fig.suptitle("Task 1A.1, fold 0, MSE, 2000 epochs")
    fig.tight_layout()
    savefig(fig, path)


def plot_train_val_overlay(curves, path, title, start=0, ylim=None):
    """Training and validation for several named runs, on two shared axes.

    ``start`` drops the opening epochs from the plotted range when an initial spike
    would otherwise hide the later shape. The caller says so in the caption.
    """
    fig, axes = plt.subplots(1, 2, figsize=(8.8, 3.6), sharex=True)
    for ax, key, ylabel in (
        (axes[0], "train_mae", "train MAE (dollars)"),
        (axes[1], "val_mae", "validation MAE (dollars)"),
    ):
        for name, hist in curves:
            ax.plot(_series(hist[key]), label=name)
        if start:
            ax.set_xlim(start, None)
        ax.set_xlabel("epoch")
        ax.set_ylabel(ylabel)
        _dollars(ax)
        if ylim and key in ylim:
            ax.set_ylim(*ylim[key])
    for ax in axes:
        ax.legend(frameon=False, fontsize=8)
    fig.suptitle(title)
    fig.tight_layout()
    savefig(fig, path)


def plot_bars(names, means, stds, path, title, ylabel="CV MAE (dollars)"):
    """Bar chart with error bars. The bars are the standard deviation across the five folds."""
    fig, ax = plt.subplots(figsize=(6.6, 4.0))
    x = np.arange(len(names))
    ax.bar(x, means, yerr=stds, width=0.72, color="C0", capsize=3, ecolor="black")
    ax.set_xticks(x)
    ax.set_xticklabels(names)
    ax.set_ylabel(ylabel)
    ax.set_title(title)
    _dollars(ax)
    fig.tight_layout()
    savefig(fig, path)


def plot_grouped_bars(categories, series, path, title, ylabel="CV MAE (dollars)"):
    """Side-by-side bars. Used for the MSE versus MAE cross-validation figure."""
    fig, ax = plt.subplots(figsize=(7.0, 4.0))
    x = np.arange(len(categories))
    width = 0.36
    for i, (name, means, stds) in enumerate(series):
        offset = (i - (len(series) - 1) / 2) * width
        ax.bar(x + offset, means, width=width, yerr=stds, capsize=3, label=name, ecolor="black")
    ax.set_xticks(x)
    ax.set_xticklabels(categories)
    ax.set_xlabel("dropout")
    ax.set_ylabel(ylabel)
    ax.set_title(title)
    ax.legend(frameon=False, ncol=len(series), loc="upper center", bbox_to_anchor=(0.5, -0.18))
    _dollars(ax)
    fig.tight_layout()
    savefig(fig, path)
