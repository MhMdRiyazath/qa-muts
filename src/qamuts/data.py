"""Windowed time-series data. Real loading from the dataset is ported in MUTS-4."""
import numpy as np
import torch


def make_windows(series: np.ndarray, lookback: int, horizon: int, stride: int = 1):
    """Split a 1-D series into (x, y) forecasting windows."""
    xs, ys = [], []
    for i in range(0, len(series) - lookback - horizon + 1, stride):
        xs.append(series[i:i + lookback])
        ys.append(series[i + lookback:i + lookback + horizon])
    return torch.tensor(np.array(xs), dtype=torch.float32), torch.tensor(np.array(ys), dtype=torch.float32)


def synthetic_series(n: int = 600, seed: int = 0) -> np.ndarray:
    """Tiny daily-cycle series so tests run without the real dataset."""
    rng = np.random.default_rng(seed)
    t = np.arange(n)
    return np.sin(2 * np.pi * t / 24) + 0.1 * rng.standard_normal(n)
