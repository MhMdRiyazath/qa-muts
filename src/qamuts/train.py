"""Full-precision training (FR2). Used for the trained model and, later, for the retrained judge (MUTS-25)."""
from __future__ import annotations

import numpy as np
import torch
from torch import nn

from .data import ElectricitySplits, WindowSet


def sample_windows(sets: list[WindowSet], max_windows: int, seed: int) -> tuple[torch.Tensor, torch.Tensor]:
    """A random sample across window sets, in proportion to their sizes."""
    rng = np.random.default_rng(seed)
    total = sum(len(s) for s in sets)
    xs, ys = [], []
    for s in sets:
        n = min(len(s), max(1, round(max_windows * len(s) / total)))
        x, y = s.get(np.sort(rng.choice(len(s), size=n, replace=False)))
        xs.append(x)
        ys.append(y)
    return torch.cat(xs), torch.cat(ys)


def train_fp(model: nn.Module, x: torch.Tensor, y: torch.Tensor, epochs: int = 10, lr: float = 2e-3,
             batch: int = 256, seed: int = 0) -> nn.Module:
    """Train with Adam on mean squared error. Full precision only: this never touches a quantized model."""
    gen = torch.Generator().manual_seed(seed)
    opt = torch.optim.Adam(model.parameters(), lr=lr)
    for _ in range(epochs):
        model.train()
        order = torch.randperm(len(x), generator=gen)
        for i in range(0, len(x), batch):
            idx = order[i:i + batch]
            opt.zero_grad()
            torch.mean((model(x[idx]) - y[idx]) ** 2).backward()
            opt.step()
    return model.eval()


def train_on_splits(model: nn.Module, splits: ElectricitySplits, max_windows: int = 8000, seed: int = 0, **kw) -> nn.Module:
    """Train on the training data: kept customers plus forget customers (forget data is part of training)."""
    kept, forget = splits.training_windows()
    x, y = sample_windows([kept, forget], max_windows, seed)
    return train_fp(model, x, y, seed=seed, **kw)
