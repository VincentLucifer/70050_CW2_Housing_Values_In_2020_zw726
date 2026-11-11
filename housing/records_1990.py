"""The 20,640 houses from 1990, prepared once so the attention model can look them up."""

import torch

from housing.data import (
    FEATURES,
    PATH_MLP,
    TARGET,
    encode_latlon,
    encode_price,
    load_1990,
    load_1990_stats,
    standardize,
)
from housing.models import MLP


class Records1990:
    """One prepared copy of the 1990 houses: hidden state, position code, and price."""
    def __init__(self, g2, phi, extra):
        self.g2 = g2
        self.phi = phi
        self.extra = extra
        self.g2_plus_phi = g2 + phi


@torch.no_grad()
def build_1990_records(device):
    """Run the frozen 1990 network once. Key 1 is the scalar price; key 64 is the Fourier price."""
    df = load_1990()
    _, mu, sigma, mu_y, sigma_y = load_1990_stats()
    x = standardize(df[FEATURES].to_numpy(dtype="float64"), mu, sigma)  # 1990 JSON stats, not the 2020 ones
    mlp = MLP(dropout=0.0)
    mlp.load_mlp(PATH_MLP)
    mlp.eval()
    for param in mlp.parameters():
        param.requires_grad_(False)  # attended records must not receive gradients
    g2 = mlp.features(torch.from_numpy(x)).detach().contiguous()  # second ReLU, g2 in the spec
    phi = torch.from_numpy(
        encode_latlon(df["latitude"].to_numpy(), df["longitude"].to_numpy())  # raw degrees, not standardised
    ).contiguous()
    y = df[TARGET].to_numpy(dtype="float64")
    ymin = float(y.min())
    ymax = float(y.max())
    y_unit = ((y - ymin) / (ymax - ymin)).astype("float32")  # [0, 1] from these 20,640 prices only
    psi = encode_price(y_unit)  # 64 Fourier features, used by the 2C price encoding

    def pack(extra):
        # g2 and phi are shared. Only the price part of the source token changes.
        return Records1990(
            g2.to(device),
            phi.to(device),
            torch.from_numpy(extra).to(device),
        )

    info = {
        "n_records": int(len(df)),
        "price_min": ymin,
        "price_max": ymax,
        "price_mean_1990": mu_y,
        "price_std_1990": sigma_y,
        "g2_shape": list(g2.shape),
        "phi_shape": list(phi.shape),
    }
    return {1: pack(y_unit[:, None]), 64: pack(psi)}, info
