"""Run Task 1: learning rate, dropout, moment matching, fine-tuning, and one test score."""

import argparse
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

import numpy as np

from housing.data import iter_folds, load_test, load_train
from housing.training import (
    SEED,
    configure_threads,
    evaluate_mae,
    get_device,
    prepare_batch,
    set_seed,
    train_fold,
)
from housing.result_files import load_json, save_json
from housing.models import MLP
from housing.plots import (
    plot_bars,
    plot_curve_grid,
    plot_grouped_bars,
    plot_learning_rates,
    plot_lr_low_vs_high,
    plot_pair,
)

RESULTS = ROOT / "outputs" / "results" / "task1"
FIGURES = ROOT / "outputs" / "figures" / "task1"
LR_GRID = [1e-5, 1e-4, 1e-3, 1e-2, 1e-1, 1.0]


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument(
        "--stage",
        required=True,
        choices=["a1", "a2", "a3", "a4", "b1", "b2", "a5", "after-a1"],
    )
    parser.add_argument("--lr", type=float)
    parser.add_argument("--epochs", type=int, default=2000)
    parser.add_argument("--dropout-grid", default="0,0.1,0.2,0.5,0.9")
    args = parser.parse_args()
    configure_threads()
    if args.stage == "a1":
        stage_a1()  # 1A.1: learning-rate grid, fold 0, MSE, 2000 epochs
    elif args.stage == "after-a1":
        # 1A.2 through 1B.2, once the learning rate has been chosen from the A1 curves.
        require_lr(args)
        stage_a2(args.lr, parse_grid(args.dropout_grid))  # 1A.2: dropout on fold 0
        a3 = stage_cv(args.lr, args.epochs, "mse", parse_grid(args.dropout_grid), "a3")  # 1A.3
        a4 = stage_cv(args.lr, args.epochs, "mae", parse_grid(args.dropout_grid), "a4")  # 1A.4: L1 loss
        selection = choose(a3, a4, args.lr, args.epochs)
        save_json(RESULTS / "selection.json", selection)
        print(
            f"selected {selection['loss']} dropout {selection['dropout']} "
            f"CV {selection['cv_mean']:.0f} ± {selection['cv_std']:.0f}"
        )
        stage_b1(selection)  # 1B.1: moment matching, no gradient
        stage_b2(selection)  # 1B.2: fine-tune the 1990 weights, and train once from scratch
    elif args.stage == "a2":
        require_lr(args)
        stage_a2(args.lr, parse_grid(args.dropout_grid))  # 1A.2: dropout on fold 0, MSE
    elif args.stage == "a3":
        require_lr(args)
        stage_cv(args.lr, args.epochs, "mse", parse_grid(args.dropout_grid), "a3")  # 1A.3: five-fold dropout, MSE
    elif args.stage == "a4":
        require_lr(args)
        stage_cv(args.lr, args.epochs, "mae", parse_grid(args.dropout_grid), "a4")  # 1A.4: five-fold dropout, MAE loss
    elif args.stage == "b1":
        stage_b1(load_json(RESULTS / "selection.json"))  # 1B.1: moment matching
    elif args.stage == "b2":
        stage_b2(load_json(RESULTS / "selection.json"))  # 1B.2: fine-tune versus training from scratch
    elif args.stage == "a5":
        stage_a5()  # 1A.5: retrain on all 500 rows and overwrite the saved test MAE


def stage_a1():
    """1A.1: one learning-rate grid, 2000 epochs, fold 0 only. No cross-validation."""
    df = load_train()
    # First yield only: fold 0 is the validation set (100 rows), folds 1–4 are the training set (400).
    _, train_df, val_df = next(iter_folds(df))
    device = get_device()
    runs = []
    panels = []
    # LR_GRID is the small grid. The budget is 2000; fit() stops a run early if the dollar MAE blows up.
    for lr in LR_GRID:
        print(f"A1 lr {lr:g}", flush=True)
        # Dropout stays 0 and the loss stays MSE, so the curves differ only by learning rate.
        spec = mlp_spec(0.0, transfer=False)
        _, _, hist = train_fold(train_df, val_df, spec, lr, 2000, "mse", None, device, SEED)
        runs.append(summarise_run(lr, hist))
        # Dollar MAE for train and validation. The low rates are still falling at 2000; the high rates spike or stop early.
        panels.append((f"lr {lr:g}", hist["train_mae"], hist["val_mae"]))
    # Full grid keeps every rate. The two figures below isolate the slow / chosen / diverging cases.
    # Titles and "fold": 0 both mean fold 0 was the validation set; folds 1–4 trained every run above.
    plot_curve_grid(panels, FIGURES / "1a1_learning_rate_grid.png", "Task 1A.1, fold 0, MSE, 2000 epochs")
    plot_learning_rates(runs, FIGURES / "1a1_learning_rate.png")
    plot_lr_low_vs_high(runs, FIGURES / "1a1_lr_low_vs_high.png")
    save_json(RESULTS / "a1.json", {"seed": SEED, "epochs": 2000, "loss": "mse", "fold": 0, "runs": runs})
    print_runs(runs)


def stage_a2(lr, grid):
    """1A.2: a few dropout rates on fold 0 only. No cross-validation."""
    df = load_train()
    # Same split as A1: fold 0 validates (100), folds 1–4 train (400).
    _, train_df, val_df = next(iter_folds(df))
    device = get_device()
    runs = []
    panels = []
    # Default grid is 0, 0.1, 0.2, 0.5, 0.9. MLP applies dropout to each hidden ReLU output.
    for dropout in grid:
        print(f"A2 dropout {dropout:g}", flush=True)
        # Fair comparison: only dropout changes. lr, 2000 epochs, MSE, seed, and the fold-0 split stay fixed.
        _, _, hist = train_fold(
            train_df, val_df, mlp_spec(dropout, False), lr, 2000, "mse", None, device, SEED
        )
        runs.append({"dropout": dropout, **summarise_hist(hist)})
        # Dollar MAE curves. evaluate_mae uses model.eval(), so dropout is off for train and val MAE.
        panels.append((f"dropout {dropout:g}", hist["train_mae"], hist["val_mae"]))
    # Observe the gap: without dropout train falls farther below val; a small rate pulls them closer.
    plot_curve_grid(
        panels,
        FIGURES / "1a2_dropout.png",
        f"Task 1A.2, fold 0, lr {lr:g}, MSE, 2000 epochs",
    )
    save_json(RESULTS / "a2.json", {"seed": SEED, "lr": lr, "epochs": 2000, "loss": "mse", "runs": runs})
    for row in runs:
        print(
            f"  dropout {row['dropout']:g}  train {row['final_train_mae']:.0f}  "
            f"val {row['final_val_mae']:.0f}"
        )


def stage_cv(lr, epochs, loss_name, grid, tag):
    """Shared by 1A.3 and 1A.4. A3 calls this with loss_name=\"mse\" and tag=\"a3\"."""
    # A3: lr and epochs come from A1/A2 (1e-4 and 2000). Only the dropout grid is searched here.
    df = load_train()
    device = get_device()
    rows = []
    for dropout in grid:
        fold_rows = []
        print(f"{tag} {loss_name} dropout {dropout:g}", flush=True)
        # Five-fold CV on the given fold column: each round holds out one fold (100), trains on the other four (400).
        for fold, train_df, val_df in iter_folds(df):
            _, _, hist = train_fold(
                train_df, val_df, mlp_spec(dropout, False), lr, epochs, loss_name, None, device, SEED
            )
            # Report dollar MAE at the final epoch on the held-out fold.
            fold_rows.append({"fold": fold, "final_val_mae": hist["final_val_mae"], "final_train_mae": hist["final_train_mae"]})
            print(f"  fold {fold} val {hist['final_val_mae']:.0f}", flush=True)
        vals = [row["final_val_mae"] for row in fold_rows]
        # Cross-validation MAE: mean ± sample std (ddof=1) across the five folds.
        mean = float(np.mean(vals))
        std = float(np.std(vals, ddof=1))
        rows.append({
            "dropout": dropout,
            "loss": loss_name,
            "cv_mean": mean,
            "cv_std": std,
            "folds": fold_rows,
        })
        print(f"  CV {mean:.0f} ± {std:.0f}")
    # A3 writes outputs/results/task1/a3.json. The tuned dropout is the row with lowest cv_mean (see choose()).
    save_json(RESULTS / f"{tag}.json", {"seed": SEED, "lr": lr, "epochs": epochs, "loss": loss_name, "rows": rows})
    plot_bars(
        [f"{row['dropout']:g}" for row in rows],
        [row["cv_mean"] for row in rows],
        [row["cv_std"] for row in rows],
        FIGURES / f"1{tag}_dropout_cv.png",
        f"Task 1{tag.upper()}, {loss_name.upper()}, lr {lr:g}, {epochs} epochs",
    )
    if tag == "a4" and (RESULTS / "a3.json").exists():
        a3 = load_json(RESULTS / "a3.json")
        plot_grouped_bars(
            [f"{row['dropout']:g}" for row in rows],
            [
                ("MSE", [row["cv_mean"] for row in a3["rows"]], [row["cv_std"] for row in a3["rows"]]),
                ("MAE", [row["cv_mean"] for row in rows], [row["cv_std"] for row in rows]),
            ],
            FIGURES / "1a4_mse_vs_mae.png",
            "Task 1A.3–A4, five-fold CV",
        )
    return rows


def choose(a3, a4, lr, epochs):
    """Pick the cell with the lowest mean validation MAE. Ties prefer the smaller dropout, then MSE."""
    candidates = list(a3) + list(a4)
    best = min(candidates, key=lambda row: (row["cv_mean"], row["dropout"], 0 if row["loss"] == "mse" else 1))
    return {
        "seed": SEED,
        "lr": lr,
        "epochs": epochs,
        "dropout": best["dropout"],
        "loss": best["loss"],
        "cv_mean": best["cv_mean"],
        "cv_std": best["cv_std"],
        "folds": best["folds"],
        "reason": "lowest five-fold mean validation MAE at the final epoch",
    }


def stage_b1(selection):
    """1B.1 moment matching: keep f^1990 fixed, replace 1990 means/stds with 2020 ones."""
    df = load_train()
    device = get_device()
    set_seed(SEED)
    # Load the provided 1990 MLP. Weights stay frozen; there is no Adam step in this stage.
    net = MLP(dropout=0.0)
    from housing.data import PATH_MLP
    net.load_mlp(PATH_MLP)
    net.to(device)
    net.eval()
    fold_rows = []
    # Five-fold CV. Each fold: μ,σ from the 400 training rows; score the 100 validation rows.
    for fold, train_df, val_df in iter_folds(df):
        from housing.data import fit_stats
        # Swap statistics only: ŷ = μ_y^2020 + σ_y^2020 * f^1990((x - μ_x^2020) / σ_x^2020).
        mu_x, sigma_x, mu_y, sigma_y = fit_stats(train_df)
        batch = prepare_batch(val_df, mu_x, sigma_x, mu_y, sigma_y, device)
        mae = evaluate_mae(net, batch, mu_y, sigma_y, None)
        fold_rows.append({"fold": fold, "final_val_mae": mae})
        print(f"B1 fold {fold} val {mae:.0f}", flush=True)
    vals = [row["final_val_mae"] for row in fold_rows]
    # Compare against the Task 1A selected MLP (MAE loss, dropout 0) on the same folds.
    result = {
        "cv_mean": float(np.mean(vals)),
        "cv_std": float(np.std(vals, ddof=1)),
        "folds": fold_rows,
        "reference_cv_mean": selection["cv_mean"],
        "reference_cv_std": selection["cv_std"],
        "reference": "Task 1A selected model",
    }
    save_json(RESULTS / "b1.json", result)
    plot_bars(
        ["Task 1A MLP", "Moment matching"],
        [selection["cv_mean"], result["cv_mean"]],
        [selection["cv_std"], result["cv_std"]],
        FIGURES / "1b1_moment_matching.png",
        "Task 1B.1, five-fold CV",
    )
    print(f"B1 CV {result['cv_mean']:.0f} ± {result['cv_std']:.0f}")
    print(f"1A CV {selection['cv_mean']:.0f} ± {selection['cv_std']:.0f}")


def stage_b2(selection):
    """1B.2 fine-tune: 1990 init vs from-scratch, same settings, five-fold CV."""
    df = load_train()
    device = get_device()
    curves = {}
    summaries = {}
    # Fair comparison: both use selection.json (lr 1e-4, dropout 0, MAE loss, 2000 epochs, seed 0).
    # transfer=True loads mlp_1990.pt after build_model; transfer=False keeps PyTorch default init.
    for name, transfer in (("scratch", False), ("finetune", True)):
        fold_rows = []
        print(f"B2 {name}", flush=True)
        for fold, train_df, val_df in iter_folds(df):
            # Five-fold CV on 2020 data. Stats from the 400 training rows each round.
            _, _, hist = train_fold(
                train_df,
                val_df,
                mlp_spec(selection["dropout"], transfer),
                selection["lr"],
                selection["epochs"],
                selection["loss"],
                None,
                device,
                SEED,
            )
            fold_rows.append({
                "fold": fold,
                "final_val_mae": hist["final_val_mae"],
                "final_train_mae": hist["final_train_mae"],
                "train_mae": hist["train_mae"],
                "val_mae": hist["val_mae"],
            })
            print(f"  fold {fold} val {hist['final_val_mae']:.0f}", flush=True)
        vals = [row["final_val_mae"] for row in fold_rows]
        summaries[name] = {
            "cv_mean": float(np.mean(vals)),
            "cv_std": float(np.std(vals, ddof=1)),
            "folds": [{"fold": row["fold"], "final_val_mae": row["final_val_mae"]} for row in fold_rows],
        }
        # Spec asks for train/val MAE curves: keep fold 0 for the side-by-side plot below.
        curves[name] = next(row for row in fold_rows if row["fold"] == 0)
        print(f"  CV {summaries[name]['cv_mean']:.0f} ± {summaries[name]['cv_std']:.0f}")
    # Does 1990 init help? On these settings finetune CV is worse; fold-0 curves show train falling while val rises.
    plot_pair(
        curves["scratch"],
        curves["finetune"],
        "from scratch",
        "1990 init",
        FIGURES / "1b2_finetune.png",
        "Task 1B.2, fold 0, same training settings",
    )
    save_json(
        RESULTS / "b2.json",
        {
            "settings": {
                "lr": selection["lr"],
                "epochs": selection["epochs"],
                "dropout": selection["dropout"],
                "loss": selection["loss"],
                "seed": SEED,
            },
            "scratch": summaries["scratch"],
            "finetune": summaries["finetune"],
            "fold0": {
                "scratch": {"train_mae": curves["scratch"]["train_mae"], "val_mae": curves["scratch"]["val_mae"]},
                "finetune": {"train_mae": curves["finetune"]["train_mae"], "val_mae": curves["finetune"]["val_mae"]},
            },
        },
    )


def stage_a5():
    """Retrain the selected model on all 500 rows and overwrite the saved test MAE."""
    path = RESULTS / "test_mae.json"
    # Hyperparameters fixed by A1–A4 (selection.json): lr 1e-4, 2000 epochs, dropout 0,
    # loss = MAE on the standardised price (L1), seed 0, MLP from scratch.
    selection = load_json(RESULTS / "selection.json")
    device = get_device()
    train_df = load_train().reset_index(drop=True)
    print("A5 train on all 500", flush=True)
    # val_df=None: mean/std from all 500 rows; no validation curve. Loss name comes from selection["loss"].
    model, stats, hist = train_fold(
        train_df,
        None,
        mlp_spec(selection["dropout"], False),
        selection["lr"],
        selection["epochs"],
        selection["loss"],
        None,
        device,
        SEED,
    )
    # Test set uses the 500-row stats only. evaluate_mae reports dollars with dropout off.
    test_batch = prepare_batch(
        load_test(),
        np.asarray(stats["mu_x"]),
        np.asarray(stats["sigma_x"]),
        stats["mu_y"],
        stats["sigma_y"],
        device,
    )
    test_mae = evaluate_mae(model, test_batch, stats["mu_y"], stats["sigma_y"], None)
    payload = {
        "test_mae": test_mae,
        "final_train_mae": hist["final_train_mae"],
        "settings": selection,
    }
    save_json(path, payload)
    print(f"A5 test MAE {test_mae:.1f}")


def mlp_spec(dropout, transfer):
    return {
        "kind": "mlp",
        "dropout": dropout,
        "transfer": transfer,
    }


def summarise_run(lr, hist):
    row = {"lr": lr, **summarise_hist(hist)}
    return row


def summarise_hist(hist):
    train0 = hist["train_mae"][0]
    return {
        "epoch0_train_mae": train0,
        "epoch0_val_mae": hist["val_mae"][0],
        "final_train_mae": hist["final_train_mae"],
        "final_val_mae": hist["final_val_mae"],
        "best_val_mae": hist["best_val_mae"],
        "best_epoch": hist["best_epoch"],
        "exploded": hist["exploded"],
        "epochs_ran": hist["epochs_ran"],
        "train_mae": hist["train_mae"],
        "val_mae": hist["val_mae"],
    }


def print_runs(runs):
    for row in runs:
        print(
            f"  lr {row['lr']:g}  start {row['epoch0_train_mae']:.0f}  "
            f"train {row['final_train_mae']:.0f}  val {row['final_val_mae']:.0f}  "
            f"best val {row['best_val_mae']:.0f} @ {row['best_epoch']}  "
            f"exploded {row['exploded']}"
        )


def parse_grid(text):
    return [float(part) for part in text.split(",") if part != ""]


def require_lr(args):
    if args.lr is None:
        raise SystemExit("--lr is required for this stage")


if __name__ == "__main__":
    main()
