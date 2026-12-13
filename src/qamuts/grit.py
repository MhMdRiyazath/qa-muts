"""GRIT (working name, see unlearner.METHOD_NAME / O2): move WHICH integers, by exactly one grid step.

Plain-English picture (the approved design is notes/grit-design.md)
-------------------------------------------------------------------
A quantized weight is a whole number on a grid. Old methods work out how FAR a weight should move as a small
float and then round it, and below INT8 the rounding erases the move. GRIT chooses WHICH integers move and moves
each by exactly +1 or -1 grid step, so the size of the gradient no longer matters, only its sign and its rank.

One round:
  1. ask the controller (no judge): stop?
  2. demand  = |slope of forget error| x scale        (how much one step on this integer changes the forget error)
  3. protect = |slope of kept error|   x scale        (how much one step on this integer would hurt kept customers)
  4. take the top-k integers by demand / protect, move each one step in the direction that RAISES the forget error
  5. repair: one short step on kept windows with stochastic rounding
k shrinks as the forget error nears the never-seen error, down to one integer, so it does not jump past.

Every write to q goes through `Updater.apply` -> `apply_step` (FR4). The only float is the gradient of one step.
No judge, no retrained model, no float copy of the model (C1 to C3).

Switches (`targeted`, `protect`, `exact_step`, `repair`, `use_controller`) exist ONLY for the ablation E8:
each one removes one part. The default is the full method.
"""
from __future__ import annotations

import math

import torch
from torch import nn

from .controller import Controller, ControllerConfig, ControlData
from .unlearner import ForgetRequest, UnlearnResult, Unlearner, mse_loss
from .updater import Updater, weight_grads
from .checker import window_errors
from .quantizer import qlayers, snapshot_q


class Grit(Unlearner):
    name = "grit"
    float_exceptions = ()                      # none: only the one-step gradient, dropped at once

    def __init__(self, rounding: str = "nearest", steps: int = 60, lr: float = 0.02, batch: int = 64, seed: int = 0,
                 control: ControlData | None = None, controller_cfg: ControllerConfig | None = None,
                 k_fraction: float = 0.005, repair_steps: int = 10, repair_tol: float = 1.03, k_max_fraction: float = 0.25, targeted: bool = True, protect: bool = True, exact_step: bool = True,
                 repair: bool = True, use_controller: bool = True):
        super().__init__(rounding, steps, lr, batch, seed)
        self.control, self.controller_cfg = control, controller_cfg
        self.k_fraction, self.repair_steps, self.repair_tol, self.k_max_fraction = k_fraction, repair_steps, repair_tol, k_max_fraction
        self.targeted, self.protect, self.exact_step, self.repair, self.use_controller = \
            targeted, protect, exact_step, repair, use_controller
        self.verdict = "not_run"
        self.controller: Controller | None = None

    # ---- helpers
    def _rank_and_move(self, up: Updater, model: nn.Module, f, k, n_move_frac: float) -> int:
        layers = qlayers(model)
        _, gf = weight_grads(model, lambda m: mse_loss(m, f[0], f[1]))
        gk = weight_grads(model, lambda m: mse_loss(m, k[0], k[1]))[1] if self.protect else {}
        names = [n for n in layers if n in gf]
        total = sum(layers[n].q.numel() for n in names)
        n_move = max(1, math.ceil(n_move_frac * total))
        scores = []
        for n in names:
            demand = gf[n].abs() * layers[n].scale
            if self.targeted:
                prot = (gk[n].abs() * layers[n].scale) if self.protect else torch.zeros_like(demand)
                s = demand / (prot + 1e-12 + prot.mean() * 1e-3)
            else:                                        # ablation (a): random integers
                s = torch.rand(demand.shape, generator=self.gen)
            scores.append(s.flatten())
        flat = torch.cat(scores)
        kth = min(n_move, flat.numel())
        threshold = torch.topk(flat, kth).values[-1]
        changed = 0
        for n, s in zip(names, scores):
            mask = (s >= threshold).view(gf[n].shape)
            direction = torch.sign(gf[n])                # raise the forget error: move WITH the gradient of that error
            if self.exact_step:
                u = direction * layers[n].scale * mask   # exactly one grid step
            else:                                        # ablation (c)/(d): a float step, then the layer's rounding
                u = self.lr * gf[n] * mask
            changed += up.apply(n, u)
        return changed

    def _next_fraction(self, frac: float, model: nn.Module) -> float:
        """Self-tuning bite size from the controller's readings only (no judge): one grid step is tiny at INT8 and
        huge at INT4, so the number of integers moved per round has to adapt. Too little progress: double it.
        Close to jumping past the target: halve it (down to one integer)."""
        h = self.controller.history
        if len(h) < 2:
            return frac
        gain, remaining = h[-1].forget_error - h[-2].forget_error, max(h[-2].distance, 1e-12)
        if gain < 0.05 * remaining:
            return min(frac * 2, self.k_max_fraction)
        if gain > 0.5 * remaining:
            return frac / 2
        return frac

    def _move_without_jumping(self, up: Updater, model: nn.Module, f, k, frac: float) -> tuple[int, float]:
        """Try a round; if it would jump PAST the never-seen error (overshoot), undo it exactly and retry with half
        as many integers, down to one. Undo goes through apply_step too (the opposite whole steps)."""
        if self.controller is None:
            return self._rank_and_move(up, model, f, k, frac), frac
        d, layers = self.control, qlayers(model)
        for _ in range(8):
            before = snapshot_q(model)
            changed = self._rank_and_move(up, model, f, k, frac)
            with torch.no_grad():
                e_f = float(window_errors(model, d.forget_x, d.forget_y).mean())
                e_n = float(window_errors(model, d.never_x, d.never_y).mean())
            if e_f <= e_n + self.controller.tolerance or frac * sum(l.q.numel() for l in layers.values()) <= 1:
                return changed, frac
            for n, layer in layers.items():                       # exact undo, one apply_step per layer
                up.apply(n, (before[n].float() - layer.q.float()) * layer.scale)
            frac /= 2
        return changed, frac

    def unlearn(self, model: nn.Module, req: ForgetRequest) -> UnlearnResult:
        self.gen = torch.Generator().manual_seed(self.seed)
        up = Updater(model, self.rounding, self.seed)
        fix = Updater(model, "stochastic", self.seed + 1)           # repair step uses stochastic rounding
        self.controller = Controller(self.control, self.controller_cfg) if (self.use_controller and self.control) else None
        losses, step, last_changed = [], 0, None
        frac = self.k_fraction
        with torch.no_grad():                                       # the kept error to get back to (kept TRAINING windows)
            probe = slice(0, min(512, len(req.kept_x)))
            kept0 = float(mse_loss(model, req.kept_x[probe], req.kept_y[probe]))
        while True:
            if self.controller is not None:
                if self.controller.should_stop(step, model, last_changed):
                    break
                frac = self._next_fraction(frac, model)
            elif step >= self.steps:
                break
            f = self._batch(req.forget_x, req.forget_y)
            k = self._batch(req.kept_x, req.kept_y)
            last_changed, frac = self._move_without_jumping(up, model, f, k, frac)
            losses.append(float(mse_loss(model, f[0], f[1]).detach()))
            if self.repair:
                for _ in range(self.repair_steps):                  # repair until kept error is back near where it started
                    with torch.no_grad():
                        now = float(mse_loss(model, req.kept_x[probe], req.kept_y[probe]))
                    if now <= self.repair_tol * kept0:
                        break
                    k = self._batch(req.kept_x, req.kept_y)
                    fix.step(lambda m: mse_loss(m, k[0], k[1]), self.lr)
            step += 1
        self.verdict = self.controller.verdict if self.controller else "fixed_steps"
        return UnlearnResult(step, up.changed_total + fix.changed_total, up.calls + fix.calls, losses)
