"""Post-training weight quantization to signed integers (simulated)."""
import copy
import torch
from torch import nn


class Quantizer:
    def __init__(self, bits: int = 8, per_channel: bool = True):
        self.bits = bits
        self.per_channel = per_channel
        self.qmax = 2 ** (bits - 1) - 1

    def quantize_tensor(self, w: torch.Tensor):
        """Return (integer weights, scale)."""
        if self.per_channel:
            amax = w.abs().amax(dim=1, keepdim=True)
        else:
            amax = w.abs().max()
        scale = (amax / self.qmax).clamp_min(1e-12)
        q = torch.round(w / scale).clamp(-self.qmax - 1, self.qmax)
        return q, scale

    def quantize_model(self, model: nn.Module) -> nn.Module:
        """Copy of the model with every Linear layer's weights snapped to the integer grid."""
        out = copy.deepcopy(model)
        for m in out.modules():
            if isinstance(m, nn.Linear):
                q, s = self.quantize_tensor(m.weight.data)
                m.weight.data = q * s
        return out
