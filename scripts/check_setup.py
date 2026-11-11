"""Check the 1990 network and the 17,089 parameter count before the long runs."""

import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

import numpy as np
import torch

from housing.data import (
    FEATURES,
    PATH_MLP,
    TARGET,
    encode_latlon,
    fit_stats,
    load_1990,
    load_1990_stats,
    load_train,
    standardize,
)
from housing.training import configure_threads, get_device, prepare_batch, set_seed, train_fold
from housing.records_1990 import build_1990_records
from housing.models import CrossAttentionRegressor, MLP, n_trainable


def main():
    configure_threads()
    device = get_device()
    print("device", device, "threads", torch.get_num_threads())

    train = load_train()
    # The given folds must be five groups of 100. Later stages trust this split.
    print("train", len(train), "folds", train["fold"].value_counts().sort_index().to_dict())

    raw = load_1990()
    meta, mu, sigma, mu_y, sigma_y = load_1990_stats()
    # The JSON standard deviations are population std (ddof=0). torch.std would not match.
    recomputed_mu, recomputed_sigma, recomputed_muy, recomputed_sigy = fit_stats(raw)
    print("max |mu - recomputed|", np.max(np.abs(recomputed_mu - mu)))
    print("max |sigma - recomputed|", np.max(np.abs(recomputed_sigma - sigma)))
    print("price mean diff", abs(recomputed_muy - mu_y), "std diff", abs(recomputed_sigy - sigma_y))

    # Loading check: the frozen 1990 MLP, with the JSON statistics, on the first five 1990 rows.
    mlp = MLP(dropout=0.0)
    mlp.load_mlp(PATH_MLP)
    mlp.eval()
    inputs = np.asarray(meta["loading_check"]["inputs"], dtype=np.float64)
    expected = np.asarray(meta["loading_check"]["predicted_price"], dtype=np.float64)
    first = raw[FEATURES].iloc[:5].to_numpy(dtype=np.float64)
    print("first five rows match loading_check", np.allclose(first, inputs))
    x = torch.from_numpy(standardize(inputs, mu, sigma))
    with torch.no_grad():
        pred = mlp(x).numpy() * sigma_y + mu_y  # back to dollars
    err = np.max(np.abs(pred - expected))
    print("loading_check max abs error", err)
    print("predicted", np.round(pred, 1).tolist())
    if err > 0.2:
        raise SystemExit("loading check failed")  # the JSON prices are stored to 0.1 dollar

    # 4673 is the MLP. 17089 adds the three projections. LoRA, layer norm and the price code change the count.
    assert n_trainable(MLP()) == 4673
    assert n_trainable(CrossAttentionRegressor()) == 17089
    assert n_trainable(CrossAttentionRegressor(lora_rank=4)) == 6217
    assert n_trainable(CrossAttentionRegressor(layer_norm=True)) == 17601
    assert n_trainable(CrossAttentionRegressor(extra_dim=64)) == 25153
    print("parameter counts ok")

    memories, info = build_1990_records(device)
    print("1990 records", info)
    assert memories[1].g2.shape == (20640, 64)  # frozen second hidden state
    assert memories[1].phi.shape == (20640, 64)  # Fourier code of latitude and longitude
    assert memories[1].extra.shape == (20640, 1)  # 1990 price scaled to [0, 1]
    assert memories[64].extra.shape == (20640, 64)  # the same price as 64 Fourier features
    phi = encode_latlon(train["latitude"].to_numpy(), train["longitude"].to_numpy())
    assert phi.shape == (500, 64)
    assert np.isfinite(phi).all()

    spec = {
        "kind": "attn",
        "dropout": 0.0,
        "proj_dropout": 0.0,
        "attn_dropout": 0.0,
        "lora_rank": 4,
        "layer_norm": False,
        "extra_dim": 1,
        "transfer": False,
    }
    set_seed(0)
    model = CrossAttentionRegressor(lora_rank=4)
    assert torch.count_nonzero(model.w_q.B) == 0  # B starts at zero, so the low-rank path is zero
    frozen = model.w_q.base.weight.detach().clone()  # W0 must stay at this value after a step
    fold, tr, va = next(__import__("housing.data", fromlist=["iter_folds"]).iter_folds(train))
    assert fold == 0
    t0 = time.perf_counter()
    _, _, hist = train_fold(tr, va, spec, lr=1e-2, epochs=1, loss_name="mse", records=memories[1], device=device, seed=0)
    dt = time.perf_counter() - t0
    print(f"one attention epoch (with metrics): {dt:.2f}s")
    print(f"rough 2000-epoch run: {dt * 2000 / 60:.1f} min")
    print("epoch0 val", round(hist["val_mae"][0]), "after 1 step", round(hist["final_val_mae"]))
    # The timed model is a different instance. Check LoRA freeze on a local step.
    model.to(device)
    batch = prepare_batch(*_stats_and_frames(tr, device))
    x, y_std, _, phi_b = batch
    opt = torch.optim.Adam([p for p in model.parameters() if p.requires_grad], lr=1e-2)
    model.train()
    loss = torch.nn.functional.mse_loss(model(x, phi_b, memories[1]), y_std)
    loss.backward()
    opt.step()
    assert torch.equal(model.w_q.base.weight.cpu(), frozen)
    assert torch.count_nonzero(model.w_q.B) > 0
    print("LoRA freeze ok")


def _stats_and_frames(df, device):
    from housing.data import fit_stats
    mu_x, sigma_x, mu_y, sigma_y = fit_stats(df)
    return df, mu_x, sigma_x, mu_y, sigma_y, device


if __name__ == "__main__":
    main()
