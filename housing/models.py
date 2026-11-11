"""The Task 1 MLP, and the Task 2 cross-attention over the 1990 records.

The 1990 checkpoint was saved from Sequential(Linear, ReLU, Linear, ReLU, Linear).
The ReLU modules stay in that Sequential so load_state_dict lines up with keys 0, 2 and 4.
The real forward pass is written out in features, so dropout can sit after each hidden layer.
"""

import math

import torch
from torch import nn
from torch.nn import functional as F


def n_trainable(model):
    """Number of parameters that still receive gradients. Frozen LoRA bases are left out."""
    return sum(p.numel() for p in model.parameters() if p.requires_grad)


class MLP(nn.Module):
    """Two ReLU hidden layers, 64 units each. Matches mlp_1990.pt."""

    def __init__(self, dropout=0.0):
        super().__init__()
        self.backbone = nn.Sequential(
            nn.Linear(6, 64),
            nn.ReLU(),
            nn.Linear(64, 64),
            nn.ReLU(),
            nn.Linear(64, 1),
        )
        self.drop_p = float(dropout)

    def features(self, x):
        """Output of the second ReLU, called h2 in the spec. Dropout is applied here while training."""
        h = self.backbone[1](self.backbone[0](x))
        h = F.dropout(h, self.drop_p, training=self.training)
        h = self.backbone[3](self.backbone[2](h))
        h = F.dropout(h, self.drop_p, training=self.training)
        return h

    def forward(self, x, phi=None, memory=None):
        """phi and memory are unused. They are accepted so this module can share the training loop with attention."""
        return self.backbone[4](self.features(x)).squeeze(-1)

    def load_mlp(self, path):
        """Load mlp_1990.pt. Keys 0, 2 and 4 are the three linear layers."""
        self.backbone.load_state_dict(_load_state_dict(path))


class Projection(nn.Module):
    """Bias-free linear map used for WQ, WK and WV.

    With rank > 0 the map is LoRA: W = W0 + BA. B starts at zero and W0 is frozen,
    so the low-rank path is zero at the first step and the map matches a plain linear layer.
    """

    def __init__(self, in_features, out_features, rank=0, drop=0.0):
        super().__init__()
        self.rank = int(rank)
        self.drop = float(drop)
        self.base = nn.Linear(in_features, out_features, bias=False)
        if self.rank > 0:
            self.base.weight.requires_grad_(False)
            self.A = nn.Parameter(torch.empty(self.rank, out_features))
            self.B = nn.Parameter(torch.zeros(in_features, self.rank))
            nn.init.kaiming_uniform_(self.A, a=math.sqrt(5))

    def forward(self, x):
        weight = self.base.weight
        if self.rank > 0:
            weight = weight + (self.B @ self.A).transpose(0, 1)
        if self.training and self.drop > 0.0:
            # Drop individual weight entries and divide by the keep probability, so the expected weight is unchanged.
            keep = torch.bernoulli(torch.full_like(weight, 1.0 - self.drop))
            weight = weight * keep / (1.0 - self.drop)
        return F.linear(x, weight)


class CrossAttentionRegressor(nn.Module):
    """A 2020 MLP whose second hidden state attends over every 1990 record.

    The spec writes q = W_Q^T r with W_Q shaped (64, dk). nn.Linear stores the
    same matrix as (dk, 64) and applies the same product. The price is read
    from h2 + context, not from h2 alone.
    """

    def __init__(
        self,
        dk=64,
        dropout=0.0,
        proj_dropout=0.0,
        attn_dropout=0.0,
        lora_rank=0,
        layer_norm=False,
        extra_dim=1,
    ):
        super().__init__()
        self.dk = int(dk)
        self.extra_dim = int(extra_dim)
        self.attn_dropout = float(attn_dropout)
        self.layer_norm = bool(layer_norm)
        self.mlp = MLP(dropout=dropout)
        source_dim = 64 + self.extra_dim
        rank = int(lora_rank)
        self.w_q = Projection(64, self.dk, rank, proj_dropout)
        self.w_k = Projection(source_dim, self.dk, rank, proj_dropout)
        self.w_v = Projection(source_dim, 64, rank, proj_dropout)
        if self.layer_norm:
            self.ln_h = nn.LayerNorm(64)
            self.ln_phi_q = nn.LayerNorm(64)
            self.ln_g = nn.LayerNorm(64)
            self.ln_phi_m = nn.LayerNorm(64)

    def load_mlp(self, path):
        """Replace only the MLP weights. The attention initialisation is left as it was."""
        self.mlp.load_mlp(path)

    def forward(self, x, phi, memory):
        """x is standardised with the 2020 training statistics. phi is built from raw latitude and longitude."""
        h2 = self.mlp.features(x)
        if self.layer_norm:
            query = self.ln_h(h2) + self.ln_phi_q(phi)
            source = self.ln_g(memory.g2) + self.ln_phi_m(memory.phi)
        else:
            query = h2 + phi
            source = memory.g2_plus_phi
        tokens = torch.cat([source, memory.extra], dim=-1)
        q = self.w_q(query)
        k = self.w_k(tokens)
        v = self.w_v(tokens)
        context = self._context(q, k, v)
        return self.mlp.backbone[4](h2 + context).squeeze(-1)

    def _context(self, q, k, v):
        """Softmax runs over the 1990 records. After attention dropout, each row is renormalised so the weights still sum to 1."""
        scores = q @ k.transpose(0, 1) / math.sqrt(self.dk)
        weights = torch.softmax(scores, dim=-1)
        if self.training and self.attn_dropout > 0.0:
            keep = torch.bernoulli(torch.full_like(weights, 1.0 - self.attn_dropout))
            weights = weights * keep
            weights = weights / weights.sum(dim=-1, keepdim=True).clamp_min(1e-8)
        return weights @ v


def build_model(spec):
    """Build either the MLP or the attention model from a small dictionary. Attention fields are ignored when kind is mlp."""
    if spec["kind"] == "mlp":
        return MLP(dropout=spec["dropout"])
    return CrossAttentionRegressor(
        dk=spec.get("dk", 64),
        dropout=spec["dropout"],
        proj_dropout=spec.get("proj_dropout", 0.0),
        attn_dropout=spec.get("attn_dropout", 0.0),
        lora_rank=spec.get("lora_rank", 0),
        layer_norm=spec.get("layer_norm", False),
        extra_dim=spec.get("extra_dim", 1),
    )


def _load_state_dict(path):
    """Newer PyTorch accepts weights_only. Older versions do not, so both are tried."""
    try:
        return torch.load(path, map_location="cpu", weights_only=True)
    except TypeError:
        return torch.load(path, map_location="cpu")
