"""Turn the 1990 records into a memory the attention model can reuse.

g2 is the second hidden layer of the frozen 1990 MLP and is not updated.
The price is stored either as one value in [0, 1], or as the 64-dimensional Fourier code from Task 2C.
"""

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


class Memory:
    """One frozen 1990 memory. Without layer norm the model uses the precomputed sum of g2 and the position code."""
    def __init__(self, g2, phi, extra):
        self.g2 = g2
        self.phi = phi
        self.extra = extra
        self.g2_plus_phi = g2 + phi


@torch.no_grad()
def build_memories(device):
    """Compute g2 once, then pack both price encodings. Key 1 is the scalar price and key 64 is the Fourier code."""
    df = load_1990()
    _, mu, sigma, mu_y, sigma_y = load_1990_stats()
    x = standardize(df[FEATURES].to_numpy(dtype="float64"), mu, sigma)
    mlp = MLP(dropout=0.0)
    mlp.load_mlp(PATH_MLP)
    mlp.eval()
    for param in mlp.parameters():
        param.requires_grad_(False)
    g2 = mlp.features(torch.from_numpy(x)).detach().contiguous()
    phi = torch.from_numpy(
        encode_latlon(df["latitude"].to_numpy(), df["longitude"].to_numpy())
    ).contiguous()
    y = df[TARGET].to_numpy(dtype="float64")
    ymin = float(y.min())
    ymax = float(y.max())
    y_unit = ((y - ymin) / (ymax - ymin)).astype("float32")
    psi = encode_price(y_unit)

    def pack(extra):
        return Memory(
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
