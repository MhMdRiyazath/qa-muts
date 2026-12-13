"""Updater: the ONE place where integer weights change (FR4).

Every unlearning method, the new one and all old ones, changes `q` only by calling `apply_step`.
Plain-English picture: a method decides how it wants a float weight to move, `u` (for example
minus learning-rate times gradient). Because the stored weight is an integer in steps of `scale`,
`u / scale` is "how many steps". We round that to whole steps (nearest, or stochastic), add it to q,
clamp to the bit width, and count how many integers really changed. The scale is never touched.

Why stochastic rounding exists: below INT8 a typical update is smaller than half a step, so
"nearest" rounds it to zero and nothing changes (core gap 2). Stochastic rounding moves an integer by
one step with probability equal to the fractional part, so on average the update is kept.
"""
from __future__ import annotations

from typing import Callable

import torch
from torch import nn

from .quantizer import QLinear, int_range, qlayers

ROUNDINGS = ("nearest", "stochastic")


def apply_step(layer: QLinear, u: torch.Tensor, rounding: str = "nearest",
               generator: torch.Generator | None = None) -> int:
    """Move the layer's integers by the float update `u` (same shape as the weight). Returns how many changed."""
    if rounding not in ROUNDINGS:
        raise ValueError(f"rounding must be one of {ROUNDINGS}")
    steps = u / layer.scale                                  # update measured in quantization steps
    if rounding == "nearest":
        whole = torch.round(steps)
    else:
        low = torch.floor(steps)
        up = (torch.rand(steps.shape, generator=generator, device=steps.device) < (steps - low)).float()
        whole = low + up
    qmin, qmax = int_range(layer.bits)
    new_q = (layer.q.float() + whole).clamp(qmin, qmax).to(torch.int8)
    changed = int((new_q != layer.q).sum().item())
    layer.q.copy_(new_q)                                     # the single in-place write of q anywhere
    return changed


def weight_grads(model: nn.Module, loss_fn: Callable[[nn.Module], torch.Tensor]) -> tuple[float, dict[str, torch.Tensor]]:
    """Gradient of the loss with respect to each layer's dequantized weight. No float weight is kept:
    the float copy exists only for this call and is dropped at the end."""
    layers = qlayers(model)
    for m in layers.values():
        m._capture, m._w = True, None
    try:
        loss = loss_fn(model)
        used = {n: m._w for n, m in layers.items() if m._w is not None}
        grads = torch.autograd.grad(loss, list(used.values()), allow_unused=True)
        out = {n: g for n, g in zip(used, grads) if g is not None}
    finally:
        for m in layers.values():
            m._capture, m._w = False, None
    return float(loss.detach()), out


class Updater:
    """Runs gradient-style steps on a quantized model and keeps the books (calls, integers changed)."""

    def __init__(self, model: nn.Module, rounding: str = "nearest", seed: int = 0):
        if rounding not in ROUNDINGS:
            raise ValueError(f"rounding must be one of {ROUNDINGS}")
        self.model, self.rounding = model, rounding
        self.generator = torch.Generator().manual_seed(seed)
        self.calls = 0                 # number of apply_step calls (the tests compare it with q's version counters)
        self.changed_total = 0         # sum of integers changed over all steps (an integer changed twice counts twice)

    def apply(self, name: str, u: torch.Tensor) -> int:
        n = apply_step(qlayers(self.model)[name], u, self.rounding, self.generator)
        self.calls += 1
        self.changed_total += n
        return n

    def step(self, loss_fn: Callable[[nn.Module], torch.Tensor], lr: float) -> tuple[float, int]:
        """One step downhill on `loss_fn` (a method wanting to go uphill passes the negative loss)."""
        loss, grads = weight_grads(self.model, loss_fn)
        changed = sum(self.apply(n, -lr * g) for n, g in grads.items())
        return loss, changed
