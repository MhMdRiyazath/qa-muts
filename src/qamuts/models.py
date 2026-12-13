"""The three forecasting models (FR2): DLinear, MLP, PatchTST. Built from scratch (C5).

Each takes a window of the past `lookback` hours, shape [batch, lookback], and returns the next
`horizon` hours, shape [batch, horizon]. They are trained in full precision first, then the quantizer
swaps every `nn.Linear` for an integer layer. So everything that should be quantized is a plain
`nn.Linear`; attention is written by hand with Linear layers for that reason.
"""
from __future__ import annotations

import torch
from torch import nn
from torch.nn import functional as F


class DLinear(nn.Module):
    """Linear forecaster: split the window into a smooth trend (moving average) and the rest, one Linear each."""

    def __init__(self, lookback: int, horizon: int, kernel: int = 25, id_dim: int = 0):
        super().__init__()
        self.kernel, self.lookback, self.id_dim = kernel, lookback, id_dim
        self.trend = nn.Linear(lookback, horizon)
        self.rest = nn.Linear(lookback, horizon)
        self.who = nn.Linear(id_dim, horizon) if id_dim else None      # customer-ID code -> forecast offset

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        code, x = x[:, self.lookback:], x[:, :self.lookback]
        out = self._series(x)
        return out + self.who(code) if self.who is not None else out

    def _series(self, x: torch.Tensor) -> torch.Tensor:
        pad = (self.kernel - 1) // 2
        padded = F.pad(x.unsqueeze(1), (pad, pad), mode="replicate")
        trend = F.avg_pool1d(padded, self.kernel, stride=1).squeeze(1)
        return self.trend(trend) + self.rest(x - trend)


class MLP(nn.Module):
    """Plain feed-forward network: window in, forecast out."""

    def __init__(self, lookback: int, horizon: int, hidden: int = 128, id_dim: int = 0):
        super().__init__()
        self.lookback, self.id_dim = lookback, id_dim
        self.net = nn.Sequential(nn.Linear(lookback + id_dim, hidden), nn.ReLU(),
                                 nn.Linear(hidden, hidden), nn.ReLU(),
                                 nn.Linear(hidden, horizon))

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.net(x)


class _Attention(nn.Module):
    """Multi-head self-attention written with four Linear layers (so the quantizer can reach them)."""

    def __init__(self, d_model: int, n_heads: int):
        super().__init__()
        self.h, self.dk = n_heads, d_model // n_heads
        self.q, self.k, self.v, self.o = (nn.Linear(d_model, d_model) for _ in range(4))

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        b, n, d = x.shape
        split = lambda t: t.view(b, n, self.h, self.dk).transpose(1, 2)
        a = F.scaled_dot_product_attention(split(self.q(x)), split(self.k(x)), split(self.v(x)))
        return self.o(a.transpose(1, 2).reshape(b, n, d))


class _Block(nn.Module):
    """One Transformer block: attention then a small feed-forward net, each with a residual connection."""

    def __init__(self, d_model: int, n_heads: int, d_ff: int):
        super().__init__()
        self.ln1, self.ln2 = nn.LayerNorm(d_model), nn.LayerNorm(d_model)
        self.attn = _Attention(d_model, n_heads)
        self.ff1, self.ff2 = nn.Linear(d_model, d_ff), nn.Linear(d_ff, d_model)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        x = x + self.attn(self.ln1(x))
        return x + self.ff2(F.gelu(self.ff1(self.ln2(x))))


class PatchTST(nn.Module):
    """Transformer on patches: the window is cut into overlapping patches, each patch is one token.

    The window is normalised by its own mean and spread first and the forecast is scaled back
    (no learned weights in that step). LayerNorm and the position table stay float (NFR4).
    """

    def __init__(self, lookback: int, horizon: int, patch_len: int = 24, stride: int = 12,
                 d_model: int = 32, n_heads: int = 4, n_layers: int = 2, d_ff: int = 64, id_dim: int = 0):
        super().__init__()
        self.patch_len, self.stride, self.lookback, self.id_dim = patch_len, stride, lookback, id_dim
        self.who = nn.Linear(id_dim, d_model) if id_dim else None      # customer-ID code -> added to every patch token
        n_patches = (lookback - patch_len) // stride + 1
        self.embed = nn.Linear(patch_len, d_model)
        self.pos = nn.Parameter(torch.zeros(1, n_patches, d_model))
        nn.init.normal_(self.pos, std=0.02)
        self.blocks = nn.ModuleList(_Block(d_model, n_heads, d_ff) for _ in range(n_layers))
        self.ln = nn.LayerNorm(d_model)
        self.head = nn.Linear(n_patches * d_model, horizon)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        code, x = x[:, self.lookback:], x[:, :self.lookback]
        mean = x.mean(dim=1, keepdim=True)
        spread = x.std(dim=1, keepdim=True) + 1e-5
        patches = ((x - mean) / spread).unfold(1, self.patch_len, self.stride)     # [batch, n_patches, patch_len]
        h = self.embed(patches) + self.pos
        if self.who is not None:
            h = h + self.who(code).unsqueeze(1)
        for block in self.blocks:
            h = block(h)
        return self.head(self.ln(h).flatten(1)) * spread + mean


MODEL_NAMES = ("dlinear", "mlp", "patchtst")


def build_model(name: str, lookback: int, horizon: int, id_dim: int = 0) -> nn.Module:
    """Make one of the three models by name."""
    classes = {"dlinear": DLinear, "mlp": MLP, "patchtst": PatchTST}
    if name not in classes:
        raise ValueError(f"unknown model {name!r}; choose from {MODEL_NAMES}")
    return classes[name](lookback, horizon, id_dim=id_dim)


def repeat_yesterday(x: torch.Tensor, horizon: int, lookback: int | None = None) -> torch.Tensor:
    """The simple forecast every model must beat (FR2): tomorrow looks like the last `horizon` hours.
    `lookback` is given when the window carries an ID code after the series."""
    end = lookback or x.shape[1]
    return x[:, end - horizon:end]
