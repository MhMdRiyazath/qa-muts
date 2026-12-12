"""Unlearning methods (TPU and the seven baselines). Implemented in MUTS-5."""


class Unlearner:
    """Base class: every method forgets a set of windows from a quantized model."""

    name = "base"

    def unlearn(self, model, forget_data, retain_data):
        raise NotImplementedError("Implemented in MUTS-5")
