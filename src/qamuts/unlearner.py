"""Unlearning methods: the seven old methods (FR7) as baselines. The new method is added after design approval.

Every method gets the same things: a quantized model, a ForgetRequest (forget windows and kept windows),
a rounding mode, and a step budget. EVERY change to an integer weight goes through `updater.Updater` /
`apply_step` (FR4). Nothing here keeps a float copy of a quantized weight and there is no optimiser
momentum, so the only float state is what each method declares in `float_exceptions` (listed openly).

Fixed budget: the old methods have no stop rule, so each runs a fixed number of steps with a fixed
learning rate that is the same in every cell (nothing is tuned per cell).
"""
from __future__ import annotations

import copy
from dataclasses import dataclass, field

import numpy as np
import torch
from torch import nn

from .data import ElectricitySplits
from .models import build_model
from .quantizer import qlayers
from .updater import Updater

METHOD_NAME = "GRIT"        # working name of the new method (O2). Rename here only; the final name is open.


@dataclass
class ForgetRequest:
    """What a forget request carries: the windows to forget and kept windows to protect. No judge (C3)."""
    forget_x: torch.Tensor
    forget_y: torch.Tensor
    kept_x: torch.Tensor
    kept_y: torch.Tensor


def make_request(splits: ElectricitySplits, n_windows: int = 1500, seed: int = 0) -> ForgetRequest:
    """Training-period windows of the forget customers, and of the kept customers."""
    def take(ws, n, s):
        rng = np.random.default_rng(s)
        idx = np.sort(rng.choice(len(ws), size=min(n, len(ws)), replace=False))
        return ws.get(idx)
    fx, fy = take(splits.windows("forget", "train"), n_windows, seed + 10)
    kx, ky = take(splits.windows("kept", "train"), n_windows, seed + 11)
    return ForgetRequest(fx, fy, kx, ky)


@dataclass
class UnlearnResult:
    steps: int
    changed_total: int                      # sum over steps of integers changed (an integer moved twice counts twice)
    apply_calls: int
    losses: list[float] = field(default_factory=list)


def mse_loss(model: nn.Module, x: torch.Tensor, y: torch.Tensor) -> torch.Tensor:
    return torch.mean((model(x) - y) ** 2)


class Unlearner:
    """Base class. Subclasses write `loss(model, batch)`: the objective one step should go DOWNHILL on."""

    name = "base"
    float_exceptions: tuple[str, ...] = ()        # float parts this method needs, stated openly

    def __init__(self, rounding: str = "nearest", steps: int = 30, lr: float = 0.02, batch: int = 64, seed: int = 0):
        self.rounding, self.steps, self.lr, self.batch, self.seed = rounding, steps, lr, batch, seed

    # -- what a subclass provides
    def prepare(self, model: nn.Module, req: ForgetRequest) -> None:
        """Optional set-up before the first step (teachers, noise generators)."""

    def loss(self, model: nn.Module, f: tuple, k: tuple) -> torch.Tensor:
        raise NotImplementedError

    # -- shared loop
    def unlearn(self, model: nn.Module, req: ForgetRequest) -> UnlearnResult:
        self.gen = torch.Generator().manual_seed(self.seed)
        up = Updater(model, self.rounding, self.seed)
        self.prepare(model, req)
        losses = []
        for _ in range(self.steps):
            f = self._batch(req.forget_x, req.forget_y)
            k = self._batch(req.kept_x, req.kept_y)
            loss, _ = up.step(lambda m: self.loss(m, f, k), self.lr)
            losses.append(loss)
        return UnlearnResult(self.steps, up.changed_total, up.calls, losses)

    def _batch(self, x: torch.Tensor, y: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        idx = torch.randint(0, len(x), (min(self.batch, len(x)),), generator=self.gen)
        return x[idx], y[idx]


class RandLabel(Unlearner):
    """Train the model to predict RANDOM numbers on the forget windows."""
    name = "randlabel"

    def loss(self, model, f, k):
        return mse_loss(model, f[0], torch.randn(f[1].shape, generator=self.gen))


class ZeroLabel(Unlearner):
    """Train the model to predict ZERO on the forget windows."""
    name = "zerolabel"

    def loss(self, model, f, k):
        return mse_loss(model, f[0], torch.zeros_like(f[1]))


class NoisyLabel(Unlearner):
    """Train on the forget windows with NOISE added to their true targets."""
    name = "noisylabel"

    def loss(self, model, f, k):
        return mse_loss(model, f[0], f[1] + torch.randn(f[1].shape, generator=self.gen))


class MaxLoss(Unlearner):
    """Gradient ASCENT: make the error on the forget windows as large as possible."""
    name = "maxloss"

    def loss(self, model, f, k):
        return -mse_loss(model, f[0], f[1])


class TSUnlearnDual(Unlearner):
    """Dual objective: keep the error low on kept windows while pushing it up on forget windows.
    The forget term is capped (a hinge) so it cannot run away. Our reading of the dual-objective idea."""
    name = "ts_unlearn_dual"
    FORGET_WEIGHT, CAP = 1.0, 2.0

    def loss(self, model, f, k):
        up = torch.clamp(self.CAP - mse_loss(model, f[0], f[1]), min=0.0)     # 0 once the forget error reached the cap
        return mse_loss(model, k[0], k[1]) + self.FORGET_WEIGHT * up


class GaussianAmnesiac(Unlearner):
    """Shake every integer weight with Gaussian noise (sized relative to the layer), then repair on kept windows.
    Float exception: the noise tensors (they are drawn in float, added through apply_step, then dropped)."""
    name = "gaussian_amnesiac"
    float_exceptions = ("gaussian noise tensors (transient)",)
    NOISE, REPAIR_FRACTION = 0.5, 0.5          # noise std = 0.5 x the layer's weight spread; half the steps repair

    def prepare(self, model, req):
        self._noised = False

    def unlearn(self, model, req):
        self.gen = torch.Generator().manual_seed(self.seed)
        up = Updater(model, self.rounding, self.seed)
        for name, layer in qlayers(model).items():
            spread = layer.dequantized().std()
            up.apply(name, self.NOISE * spread * torch.randn(layer.q.shape, generator=self.gen))
        repair = max(1, int(self.steps * self.REPAIR_FRACTION))
        losses = []
        for _ in range(repair):
            k = self._batch(req.kept_x, req.kept_y)
            loss, _ = up.step(lambda m: mse_loss(m, k[0], k[1]), self.lr)
            losses.append(loss)
        return UnlearnResult(repair, up.changed_total, up.calls, losses)


class Blindspot(Unlearner):
    """Teacher-student. On forget windows the model copies an INCOMPETENT teacher (a randomly initialised
    model); on kept windows it copies the COMPETENT teacher (a snapshot of the original quantized model).
    Float exception: the incompetent teacher is a randomly initialised float model. The competent teacher is an
    integer copy, so no float copy of the original is kept."""
    name = "blindspot"
    float_exceptions = ("randomly initialised float 'incompetent' teacher",)

    def prepare(self, model, req):
        self.competent = copy.deepcopy(model)
        with torch.random.fork_rng():                       # do not disturb the global random state
            torch.manual_seed(self.seed)
            self.incompetent = build_model(_guess_kind(model), model.lookback, req.forget_y.shape[1], model.id_dim).eval()

    def loss(self, model, f, k):
        with torch.no_grad():
            fy, ky = self.incompetent(f[0]), self.competent(k[0])
        return mse_loss(model, f[0], fy) + mse_loss(model, k[0], ky)


def _guess_kind(model: nn.Module) -> str:
    names = {n for n, _ in model.named_children()}
    if "trend" in names:
        return "dlinear"
    if "embed" in names:
        return "patchtst"
    return "mlp"


BASELINES: dict[str, type[Unlearner]] = {c.name: c for c in
                                         (RandLabel, ZeroLabel, NoisyLabel, MaxLoss, TSUnlearnDual, GaussianAmnesiac, Blindspot)}
