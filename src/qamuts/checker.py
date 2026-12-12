"""Checker: measures how well forgetting worked. Full metrics are ported in MUTS-4."""
import torch


@torch.no_grad()
def mse(model, x: torch.Tensor, y: torch.Tensor) -> float:
    model.eval()
    return torch.mean((model(x) - y) ** 2).item()
