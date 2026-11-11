"""Train one fold with full-batch Adam, and record the error in dollars."""

import math
import os
import random

import numpy as np
import torch
from torch import nn

from housing.data import (
    FEATURES,
    PATH_MLP,
    TARGET,
    encode_latlon,
    fit_stats,
    standardize,
)
from housing.models import CrossAttentionRegressor, build_model

SEED = 0


def configure_threads():
    """Use every CPU thread. This does little once the model is on a GPU."""
    torch.set_num_threads(os.cpu_count() or 1)


def set_seed(seed):
    """Call this before building a model, so that fold starts from the same initialisation and dropout masks."""
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.backends.cudnn.deterministic = True
    torch.backends.cudnn.benchmark = False


def get_device():
    """Use CUDA when a tensor can actually run there. Otherwise stay on CPU.

    torch.cuda.is_available() is true on a GPU this PyTorch build cannot execute,
    such as a GTX 1050 Ti with the lab cu130 wheels. A one-element probe catches that
    and the rest of the run stays on CPU.
    """
    if not torch.cuda.is_available():
        return torch.device("cpu")
    try:
        torch.zeros(1, device="cuda")
        torch.cuda.synchronize()
    except Exception as exc:
        print(
            f"CUDA is visible but not usable ({type(exc).__name__}: {exc}). Using CPU.",
            flush=True,
        )
        return torch.device("cpu")
    return torch.device("cuda")


def prepare_batch(df, mu_x, sigma_x, mu_y, sigma_y, device):
    """Standardise one frame with the training statistics. Returns standardised inputs, the standardised price, the raw price, and the position code."""
    x = standardize(df[FEATURES].to_numpy(dtype=np.float64), mu_x, sigma_x)
    y_raw = df[TARGET].to_numpy(dtype=np.float64)
    y_std = ((y_raw - mu_y) / sigma_y).astype(np.float32)
    phi = encode_latlon(df["latitude"].to_numpy(), df["longitude"].to_numpy())
    return (
        torch.from_numpy(x).to(device),
        torch.from_numpy(y_std).to(device),
        torch.from_numpy(y_raw).to(device),
        torch.from_numpy(phi).to(device),
    )


def dollar_mae(pred_std, y_raw, mu_y, sigma_y):
    """Map the network output back to dollars and return the mean absolute error. The arithmetic is in float64."""
    pred = pred_std.reshape(-1).double() * sigma_y + mu_y
    return torch.mean(torch.abs(pred - y_raw.reshape(-1).double())).item()


def train_fold(train_df, val_df, spec, lr, epochs, loss_name, records, device, seed):
    """Build a fresh model, standardise from train_df only, and train.

    Pass val_df=None to skip validation. The final models, trained on all 500 rows, use that path.
    """
    set_seed(seed)
    model = build_model(spec)
    if spec.get("transfer"):
        model.load_mlp(PATH_MLP)
    model.to(device)
    mu_x, sigma_x, mu_y, sigma_y = fit_stats(train_df)
    train_batch = prepare_batch(train_df, mu_x, sigma_x, mu_y, sigma_y, device)
    val_batch = None
    if val_df is not None:
        val_batch = prepare_batch(val_df, mu_x, sigma_x, mu_y, sigma_y, device)
    if isinstance(model, CrossAttentionRegressor):
        if records is None or records.extra.shape[1] != model.extra_dim:
            raise RuntimeError("the 1990 records do not match extra_dim")
    history = fit(
        model,
        train_batch,
        val_batch,
        mu_y,
        sigma_y,
        lr,
        epochs,
        loss_name,
        records,
    )
    stats = {
        "mu_x": mu_x.tolist(),
        "sigma_x": sigma_x.tolist(),
        "mu_y": mu_y,
        "sigma_y": sigma_y,
    }
    return model, stats, history


def evaluate_mae(model, batch, mu_y, sigma_y, records, chunk=512):
    """Dollar MAE with dropout off. Large sets are scored in chunks so the test-set attention matrix stays small."""
    x, _, y_raw, phi = batch
    model.eval()
    preds = []
    with torch.no_grad():
        for start in range(0, x.shape[0], chunk):
            stop = start + chunk
            preds.append(model(x[start:stop], phi[start:stop], records))
        pred = torch.cat(preds, dim=0)
    return dollar_mae(pred, y_raw, mu_y, sigma_y)


def fit(model, train_batch, val_batch, mu_y, sigma_y, lr, epochs, loss_name, records):
    """MSE or L1 on the standardised price. Stop early if the training MAE blows up, which is what a learning rate that is too large does."""
    x, y_std, _, phi = train_batch
    # Frozen weights stay out of Adam: the 1990 MLP, and the LoRA base matrices.
    params = [p for p in model.parameters() if p.requires_grad]
    opt = torch.optim.Adam(params, lr=lr)
    # The loss is on the standardised price. The curves below are dollar MAE, which is a different number.
    criterion = nn.MSELoss() if loss_name == "mse" else nn.L1Loss()
    train_mae = []
    val_mae = []

    def record():
        # evaluate_mae switches to eval(), so dropout is off for both curves.
        train_mae.append(evaluate_mae(model, train_batch, mu_y, sigma_y, records))
        if val_batch is not None:
            val_mae.append(evaluate_mae(model, val_batch, mu_y, sigma_y, records))

    record()  # index 0 is the network before any gradient step
    exploded = False
    steps = 0
    for step in range(1, epochs + 1):
        # Full batch: one epoch is one Adam step.
        model.train()
        opt.zero_grad(set_to_none=True)
        pred = model(x, phi, records)
        loss = criterion(pred, y_std)
        if not torch.isfinite(loss):
            exploded = True
            break
        loss.backward()
        opt.step()
        steps = step
        record()
        latest = train_mae[-1]
        # A learning rate that is too large sends the dollar error past 1e8 within a few steps.
        if latest is None or not math.isfinite(latest) or latest > 1e8:
            exploded = True
            break
        if step % 500 == 0 or step == epochs:
            val_text = ""
            if val_mae:
                val_text = f"  val {val_mae[-1]:.0f}"
            print(f"  epoch {step:4d}  train {train_mae[-1]:.0f}{val_text}", flush=True)

    history = {
        "train_mae": train_mae,
        "final_train_mae": train_mae[-1],
        "exploded": exploded,
        "epochs_ran": steps,
    }
    if val_mae:
        history["val_mae"] = val_mae
        history["final_val_mae"] = val_mae[-1]
        # best_epoch counts the initial record, so 0 means the step before training.
        best_i = min(
            range(len(val_mae)),
            key=lambda i: val_mae[i] if math.isfinite(val_mae[i]) else math.inf,
        )
        history["best_val_mae"] = val_mae[best_i]
        history["best_epoch"] = best_i
    return history
