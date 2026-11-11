"""Entry point for Task 2.

fit trains one setting. It uses fold 0 unless --folds all is set.
test trains on all 500 rows and scores the test set once, and will not overwrite an existing result.
compare draws several saved fold-0 curves on one figure.
"""

import argparse
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

import numpy as np

from housing.data import iter_folds, load_test, load_train
from housing.engine import (
    SEED,
    configure_threads,
    evaluate_mae,
    get_device,
    prepare_batch,
    train_fold,
)
from housing.io_utils import load_json, save_json
from housing.memory import build_memories
from housing.plots import plot_bars, plot_curve_grid, plot_overlay

RESULTS = ROOT / "results" / "task2"
FIGURES = ROOT / "figures" / "task2"


def main():
    parser = argparse.ArgumentParser()
    sub = parser.add_subparsers(dest="cmd", required=True)

    fit = sub.add_parser("fit")
    add_model_args(fit)
    fit.add_argument("--tag", required=True)
    fit.add_argument("--folds", choices=["0", "all"], default="0")

    ablation = sub.add_parser("ablation")
    ablation.add_argument("--plan", required=True)

    test = sub.add_parser("test")
    add_model_args(test)
    test.add_argument("--tag", default="final")
    test.add_argument("--force", action="store_true")

    compare = sub.add_parser("compare")
    compare.add_argument("--tags", required=True)
    compare.add_argument("--out", required=True)
    compare.add_argument("--title", default="Task 2")
    compare.add_argument("--key", choices=["val_mae", "train_mae"], default="val_mae")

    args = parser.parse_args()
    configure_threads()
    if args.cmd == "fit":
        run_fit(args)
    elif args.cmd == "ablation":
        run_ablation(args)
    elif args.cmd == "test":
        run_test(args)
    elif args.cmd == "compare":
        run_compare(args)


def run_fit(args):
    """Train the setting given on the command line. Fold 0 by default; --folds all runs all five."""
    device = get_device()
    memories, info = build_memories(device)
    save_json(RESULTS / "memory_info.json", info)
    spec = spec_from_args(args)
    memory = None if spec["kind"] == "mlp" else memories[spec["extra_dim"]]
    df = load_train()
    splits = list(iter_folds(df))
    if args.folds == "0":
        splits = splits[:1]
    folds = []
    for fold, train_df, val_df in splits:
        print(f"{args.tag} fold {fold}", flush=True)
        _, _, hist = train_fold(
            train_df, val_df, spec, args.lr, args.epochs, args.loss, memory, device, SEED
        )
        folds.append({"fold": fold, **hist})
        print(f"  final val {hist['final_val_mae']:.0f}", flush=True)
    payload = pack_result(args.tag, spec, args.lr, args.epochs, args.loss, folds)
    save_json(RESULTS / f"{args.tag}.json", payload)
    fold0 = folds[0]
    plot_curve_grid(
        [(args.tag, fold0["train_mae"], fold0["val_mae"])],
        FIGURES / f"{args.tag}.png",
        args.tag,
    )
    if "cv_mean" in payload:
        print(f"CV {payload['cv_mean']:.0f} ± {payload['cv_std']:.0f}")


def run_ablation(args):
    """Five-fold every row of a JSON plan. Each row changes only the component being removed."""
    plan = load_json(args.plan)
    device = get_device()
    memories, info = build_memories(device)
    save_json(RESULTS / "memory_info.json", info)
    df = load_train()
    rows = []
    for row in plan["rows"]:
        spec = {
            "kind": row.get("kind", plan.get("kind", "attn")),
            "dropout": row.get("hidden_dropout", plan.get("hidden_dropout", 0.0)),
            "proj_dropout": row.get("proj_dropout", plan.get("proj_dropout", 0.0)),
            "attn_dropout": row.get("attn_dropout", plan.get("attn_dropout", 0.0)),
            "lora_rank": row.get("lora", plan.get("lora", 0)),
            "layer_norm": row.get("layer_norm", plan.get("layer_norm", False)),
            "extra_dim": 64 if row.get("price_fourier", plan.get("price_fourier", False)) else 1,
            "transfer": row.get("transfer", plan.get("transfer", False)),
            "dk": 64,
        }
        lr = row.get("lr", plan["lr"])
        epochs = row.get("epochs", plan["epochs"])
        loss_name = row.get("loss", plan["loss"])
        memory = None if spec["kind"] == "mlp" else memories[spec["extra_dim"]]
        folds = []
        print(f"ablation {row['tag']}", flush=True)
        for fold, train_df, val_df in iter_folds(df):
            _, _, hist = train_fold(train_df, val_df, spec, lr, epochs, loss_name, memory, device, SEED)
            folds.append({
                "fold": fold,
                "final_val_mae": hist["final_val_mae"],
                "final_train_mae": hist["final_train_mae"],
            })
            print(f"  fold {fold} val {hist['final_val_mae']:.0f}", flush=True)
        vals = [item["final_val_mae"] for item in folds]
        rows.append({
            "tag": row["tag"],
            "spec": spec,
            "lr": lr,
            "epochs": epochs,
            "loss": loss_name,
            "cv_mean": float(np.mean(vals)),
            "cv_std": float(np.std(vals, ddof=1)),
            "folds": folds,
        })
        print(f"  CV {rows[-1]['cv_mean']:.0f} ± {rows[-1]['cv_std']:.0f}")
    save_json(RESULTS / "ablation.json", {"seed": SEED, "rows": rows})
    plot_bars(
        [row["tag"] for row in rows],
        [row["cv_mean"] for row in rows],
        [row["cv_std"] for row in rows],
        FIGURES / "2d_ablation.png",
        "Task 2D ablation, five-fold CV",
    )


def run_test(args):
    """Train on all 500 rows, then score the test set once. An existing result file is left alone."""
    path = RESULTS / "test_mae.json"
    if path.exists() and not args.force:
        raise SystemExit(f"{path} already exists; refusing to evaluate the test set again")
    device = get_device()
    memories, _info = build_memories(device)
    spec = spec_from_args(args)
    memory = None if spec["kind"] == "mlp" else memories[spec["extra_dim"]]
    train_df = load_train().reset_index(drop=True)
    print(f"test train-all tag {args.tag}", flush=True)
    model, stats, hist = train_fold(
        train_df, None, spec, args.lr, args.epochs, args.loss, memory, device, SEED
    )
    batch = prepare_batch(
        load_test(),
        np.asarray(stats["mu_x"]),
        np.asarray(stats["sigma_x"]),
        stats["mu_y"],
        stats["sigma_y"],
        device,
    )
    test_mae = evaluate_mae(model, batch, stats["mu_y"], stats["sigma_y"], memory)
    save_json(path, {
        "tag": args.tag,
        "test_mae": test_mae,
        "final_train_mae": hist["final_train_mae"],
        "spec": spec,
        "lr": args.lr,
        "epochs": args.epochs,
        "loss": args.loss,
        "seed": SEED,
    })
    print(f"test MAE {test_mae:.1f}")


def run_compare(args):
    """Overlay the saved fold-0 curves for the given tags. Does not train."""
    tags = [tag for tag in args.tags.split(",") if tag]
    histories = []
    for tag in tags:
        doc = load_json(RESULTS / f"{tag}.json")
        fold0 = next(item for item in doc["folds"] if item["fold"] == 0)
        histories.append((tag, fold0))
    plot_overlay(histories, args.out, args.title, key=args.key)


def pack_result(tag, spec, lr, epochs, loss_name, folds):
    payload = {
        "tag": tag,
        "spec": spec,
        "lr": lr,
        "epochs": epochs,
        "loss": loss_name,
        "seed": SEED,
        "folds": folds,
    }
    if len(folds) == 5:
        vals = [fold["final_val_mae"] for fold in folds]
        payload["cv_mean"] = float(np.mean(vals))
        payload["cv_std"] = float(np.std(vals, ddof=1))
    return payload


def spec_from_args(args):
    """Pack the command-line flags into the dictionary build_model expects. Price Fourier features change the extra dimension from 1 to 64."""
    return {
        "kind": args.kind,
        "dropout": args.hidden_dropout,
        "proj_dropout": args.proj_dropout,
        "attn_dropout": args.attn_dropout,
        "lora_rank": args.lora,
        "layer_norm": args.layer_norm,
        "extra_dim": 64 if args.price_fourier else 1,
        "transfer": args.transfer,
        "dk": 64,
    }


def add_model_args(parser):
    """Flags shared by fit and test: dropout, LoRA, transferred initialisation, layer norm and the price encoding."""
    parser.add_argument("--lr", type=float, required=True)
    parser.add_argument("--epochs", type=int, default=2000)
    parser.add_argument("--loss", choices=["mse", "mae"], default="mse")
    parser.add_argument("--hidden-dropout", type=float, default=0.0)
    parser.add_argument("--proj-dropout", type=float, default=0.0)
    parser.add_argument("--attn-dropout", type=float, default=0.0)
    parser.add_argument("--lora", type=int, default=0)
    parser.add_argument("--transfer", action="store_true")
    parser.add_argument("--layer-norm", action="store_true")
    parser.add_argument("--price-fourier", action="store_true")
    parser.add_argument("--kind", choices=["attn", "mlp"], default="attn")


if __name__ == "__main__":
    main()
