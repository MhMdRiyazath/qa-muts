"""Quantizer: turn a trained model's Linear layers into real integer layers (FR3, C1, C4).

Plain-English picture
---------------------
A float weight w is stored as a small whole number q and one fixed scale s, so that w is about q * s.
`q` lives in an int8 container; at INT6 it only uses -32..31 and at INT4 only -8..7 (so INT6 and INT4
save no memory, NFR4). The layer never keeps q * s as a weight: the forward pass rebuilds it on the
fly, uses it, and throws it away. The scale is chosen once and never changes afterwards.

Three ways to pick the scale:
  channel : one scale per output row, from the row's largest absolute weight.
  tensor  : one scale for the whole layer.
  clip    : per row, but from the 99th percentile of |w|, so a few outliers are clipped (more resolution
            for the many ordinary weights).
"""
from __future__ import annotations

import copy

import torch
from torch import nn
from torch.nn import functional as F

TECHNIQUES = ("channel", "tensor", "clip")
BITS = (8, 6, 4)
CLIP_QUANTILE = 0.99


def int_range(bits: int) -> tuple[int, int]:
    """Smallest and largest integer that fits in `bits` signed bits (INT4: -8..7)."""
    return -(2 ** (bits - 1)), 2 ** (bits - 1) - 1


class QLinear(nn.Module):
    """A Linear layer holding integer weights `q` and a fixed `scale`. There is NO float weight in it.

    Biases stay float and frozen (NFR4). `q` can only be changed through `updater.apply_step` (FR4):
    assigning to `layer.q` raises, and every in-place write bumps the tensor's version counter, which
    the tests count against the number of apply_step calls.
    """

    def __init__(self, q: torch.Tensor, scale: torch.Tensor, bias: torch.Tensor | None, bits: int, technique: str):
        super().__init__()
        self.bits, self.technique = bits, technique
        self.register_buffer("q", q.to(torch.int8).contiguous())
        self.register_buffer("scale", scale.to(torch.float32).contiguous())
        self.register_buffer("bias", None if bias is None else bias.detach().clone().float())
        self._capture = False          # True only while the updater asks for gradients on the dequantized weight
        self._w: torch.Tensor | None = None
        self._ready = True

    def __setattr__(self, name, value):
        if name == "q" and getattr(self, "_ready", False):
            raise RuntimeError("q can only be changed through updater.apply_step (FR4)")
        super().__setattr__(name, value)

    def dequantized(self) -> torch.Tensor:
        """The float weight q * scale. Built on demand, never stored."""
        return self.q.float() * self.scale

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        w = self.dequantized()
        if self._capture:                       # the updater wants d(loss)/d(w); w is a short-lived leaf
            w = w.requires_grad_(True)
            self._w = w
        return F.linear(x, w, self.bias)


class Quantizer:
    """Quantizes a trained model with one technique at one bit width."""

    def __init__(self, bits: int = 8, technique: str = "channel"):
        if bits not in BITS:
            raise ValueError(f"bits must be one of {BITS}")
        if technique not in TECHNIQUES:
            raise ValueError(f"technique must be one of {TECHNIQUES}")
        self.bits, self.technique = bits, technique
        self.qmin, self.qmax = int_range(bits)

    def quantize_tensor(self, w: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        """Return (integer weights as int8, scale). Rounds to nearest and clamps to the bit width."""
        a = w.detach().abs()
        if self.technique == "tensor":
            top = a.max().reshape(1, 1)
        elif self.technique == "channel":
            top = a.amax(dim=1, keepdim=True)
        else:                                    # clip: 99th percentile of each row
            top = torch.quantile(a, CLIP_QUANTILE, dim=1, keepdim=True)
        scale = (top / self.qmax).clamp_min(1e-8)
        q = torch.round(w.detach() / scale).clamp(self.qmin, self.qmax).to(torch.int8)
        return q, scale

    def quantize_model(self, model: nn.Module, inplace: bool = False) -> nn.Module:
        """Replace every nn.Linear with a QLinear and freeze everything else (LayerNorm, position tables).

        inplace=False works on a copy, so the caller keeps the float model (needed for the reference rows
        E4/E5 and the judge). inplace=True converts the model itself: the float weights are freed (C1).
        """
        out = model if inplace else copy.deepcopy(model)
        self._swap(out)
        for p in out.parameters():
            p.requires_grad_(False)
        return out

    def _swap(self, module: nn.Module) -> None:
        for name, child in list(module.named_children()):
            if isinstance(child, nn.Linear):
                q, scale = self.quantize_tensor(child.weight)
                setattr(module, name, QLinear(q, scale, child.bias, self.bits, self.technique))
            else:
                self._swap(child)


def qlayers(model: nn.Module) -> dict[str, QLinear]:
    """All integer layers of a model, by name."""
    return {n: m for n, m in model.named_modules() if isinstance(m, QLinear)}


def snapshot_q(model: nn.Module) -> dict[str, torch.Tensor]:
    """A copy of every integer weight (int8, small): used to count how many integers changed."""
    return {n: m.q.clone() for n, m in qlayers(model).items()}


def float_weight_violations(model: nn.Module) -> list[str]:
    """Reasons this model is NOT a clean quantized model (C1, C4). Empty list = clean.

    Checks: no nn.Linear left; every QLinear stores int8 `q`; no float tensor in the model's state has the
    shape of any `q` (a hidden float copy of a weight matrix would).
    """
    problems = []
    layers = qlayers(model)
    for n, m in model.named_modules():
        if isinstance(m, nn.Linear):
            problems.append(f"{n}: still a float nn.Linear")
    for n, m in layers.items():
        if m.q.dtype != torch.int8:
            problems.append(f"{n}.q is {m.q.dtype}, not int8")
        if "weight" in m._parameters or "weight" in m._buffers:
            problems.append(f"{n} has a weight tensor")
    q_shapes = {tuple(m.q.shape) for m in layers.values()}
    for key, t in model.state_dict().items():
        owner = key.rsplit(".", 1)[0] if "." in key else ""
        is_layer_part = owner in layers and key.rsplit(".", 1)[1] in ("q", "scale", "bias")
        if t.is_floating_point() and tuple(t.shape) in q_shapes and not is_layer_part and t.dim() == 2:
            problems.append(f"{key}: float tensor shaped like an integer weight")
    return problems


def assert_no_float_weights(model: nn.Module) -> None:
    problems = float_weight_violations(model)
    if problems:
        raise AssertionError("Not a clean quantized model: " + "; ".join(problems))
