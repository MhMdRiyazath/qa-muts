"""Forecasting models. DLinear is the minimal one for now; PatchTST and MLP are ported in MUTS-4."""
import torch
from torch import nn


class DLinear(nn.Module):
    """Linear forecaster on a trend and a remainder split by a moving average."""

    def __init__(self, lookback: int, horizon: int, kernel: int = 25):
        super().__init__()
        self.kernel = kernel
        self.trend = nn.Linear(lookback, horizon)
        self.rest = nn.Linear(lookback, horizon)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        pad = (self.kernel - 1) // 2
        padded = torch.nn.functional.pad(x.unsqueeze(1), (pad, pad), mode="replicate")
        trend = torch.nn.functional.avg_pool1d(padded, self.kernel, stride=1).squeeze(1)
        return self.trend(trend) + self.rest(x - trend)
