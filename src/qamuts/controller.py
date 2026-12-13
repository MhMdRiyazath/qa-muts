"""Stop controller (FR6, MUTS-5): decides when forgetting is done, WITHOUT any retrained model (C3).

Plain-English picture
---------------------
A model that never saw customer X treats X's windows like those of any other customer it never saw.
So the target is: the model's error on the forget windows should rise until it equals its error on
never-seen customers' windows from the same time block. The controller watches this and says stop.

It uses only: the quantized model (its integer forward pass), the forget windows, kept windows and
never-seen windows. It never imports or loads the judge (a test checks that).

How close is close enough? We measure how much better the model is on data it was trained on than on data
it was not, using KEPT customers only: gap = error(kept, unseen time block) - error(kept, training block).
That is the size of a normal "seen versus unseen" difference for this model. We call the forget error
"reached" when it is within a quarter of that gap of the never-seen error (the fraction is a setting).

Verdicts
  worked            forget error is within tolerance of the never-seen error. Stop.
  already_unseen    same, but already true at step 0: there was nothing to forget.
  overshoot         forget error went PAST the never-seen error by more than the tolerance. Stop.
  stuck             the integers stopped changing (for example nearest rounding at INT4) and the target is not
                    reached. Stop; more steps would do nothing.
  budget            step budget used up without reaching the target. Stop.
  not_yet           keep going.
"""
from __future__ import annotations

from dataclasses import dataclass
from typing import Callable

import numpy as np
import torch
from torch import nn

from .checker import window_errors

STOPPING = {"worked", "already_unseen", "overshoot", "stuck", "budget"}


@dataclass(frozen=True)
class ControllerConfig:
    tol_gap_fraction: float = 0.25     # "reached" = within this fraction of the kept seen/unseen gap
    min_tol_fraction: float = 0.02     # floor: never tighter than 2% of the kept seen error (noise guard)
    patience: int = 3                  # checks with no integer changed before declaring "stuck"
    max_steps: int = 200
    target: str = "own_customer"       # "own_customer" (needs forget_val / never_val data) or "never_seen" (older idea)


@dataclass
class ControlData:
    """The ONLY data the controller sees. No judge, no retrained model (C3)."""
    forget_x: torch.Tensor
    forget_y: torch.Tensor
    never_x: torch.Tensor              # never-seen customers, same time block as the forget windows
    never_y: torch.Tensor
    kept_seen_x: torch.Tensor          # kept customers, training block
    kept_seen_y: torch.Tensor
    kept_unseen_x: torch.Tensor        # kept customers, validation block (data the model did not train on)
    kept_unseen_y: torch.Tensor
    # Optional, for the own-customer target (the way the POC did it). Customers differ in difficulty, so the
    # never-seen customers' error is a poor target; the forget customer's OWN later-period error is a better one.
    forget_val_x: torch.Tensor | None = None     # forget customer, validation block (the model never trained on it)
    forget_val_y: torch.Tensor | None = None
    never_val_x: torch.Tensor | None = None      # never-seen customers, validation block
    never_val_y: torch.Tensor | None = None


def build_control_data(splits, n: int = 1000, seed: int = 0, forget_windows: tuple | None = None) -> ControlData:
    """Fixed samples from the data module. `forget_windows` may carry the request's own forget windows."""
    def take(group, period, s):
        ws = splits.windows(group, period)
        idx = np.sort(np.random.default_rng(s).choice(len(ws), size=min(n, len(ws)), replace=False))
        return ws.get(idx)
    fx, fy = forget_windows if forget_windows else take("forget", "train", seed)
    nx, ny = take("never_seen", "train", seed + 1)
    sx, sy = take("kept", "train", seed + 2)
    ux, uy = take("kept", "val", seed + 3)
    fvx, fvy = take("forget", "val", seed + 4)
    nvx, nvy = take("never_seen", "val", seed + 5)
    return ControlData(fx, fy, nx, ny, sx, sy, ux, uy, fvx, fvy, nvx, nvy)


@dataclass
class Reading:
    forget_error: float
    never_error: float
    gap: float                          # kept seen/unseen gap, measured once at the start
    tolerance: float
    distance: float                     # never_error - forget_error (positive = still remembers)


def judge_reading(e_f: float, e_n: float, gap: float, tol: float) -> str:
    """The decision rule on four numbers (this is the part with made-up-case unit tests)."""
    eps = 1e-9                      # so that "exactly at the tolerance" is not lost to float rounding
    if abs(e_f - e_n) <= tol + eps:
        return "worked"
    if e_f > e_n + tol + eps:
        return "overshoot"
    return "not_yet"


class Controller:
    """Call `should_stop(step, model, changed)` after every step. `changed` = integers changed in that step
    (from apply_step); it is only used to notice that nothing moves any more."""

    def __init__(self, data: ControlData, cfg: ControllerConfig | None = None,
                 measure: Callable[[nn.Module, int], tuple[float, float]] | None = None):
        self.data, self.cfg = data, cfg or ControllerConfig()
        self._measure = measure             # injected only by unit tests (made-up error schedules)
        self.gap: float | None = None
        self.tolerance: float | None = None
        self.idle = 0
        self._own_target: float | None = None
        self.verdict = "not_yet"
        self.history: list[Reading] = []

    def _use_own_customer(self) -> bool:
        d = self.data
        return self.cfg.target == "own_customer" and d.forget_val_x is not None and d.never_val_x is not None

    def _errors(self, model: nn.Module, step: int) -> tuple[float, float]:
        """(forget error now, the error a model that never saw this customer would make on the same windows)."""
        if self._measure:
            return self._measure(model, step)
        d = self.data
        e_f = float(window_errors(model, d.forget_x, d.forget_y).mean())
        if self._use_own_customer():
            return e_f, self._own_target
        return e_f, float(window_errors(model, d.never_x, d.never_y).mean())

    def _calibrate(self, model: nn.Module) -> None:
        """Measure the kept seen/unseen gap once, at the start, and fix the tolerance from it."""
        d = self.data
        seen = float(window_errors(model, d.kept_seen_x, d.kept_seen_y).mean())
        unseen = float(window_errors(model, d.kept_unseen_x, d.kept_unseen_y).mean())
        self.gap = max(unseen - seen, 0.0)
        self.tolerance = max(self.cfg.tol_gap_fraction * self.gap, self.cfg.min_tol_fraction * seen)
        if self._use_own_customer():
            # time effect = how much worse never-seen customers are in the later block than in the training block
            # (they are unseen in BOTH, so this is pure time change). Divide the forget customer's later-block error by
            # it: that estimates what a model that never saw this customer would make on its training-block windows.
            time_effect = max(float(window_errors(model, d.never_val_x, d.never_val_y).mean())
                              / max(float(window_errors(model, d.never_x, d.never_y).mean()), 1e-12), 1e-6)
            self._own_target = float(window_errors(model, d.forget_val_x, d.forget_val_y).mean()) / time_effect
            self.tolerance = max(self.tolerance, self.cfg.min_tol_fraction * 2.5 * self._own_target)   # at least 5% of the target

    def calibrate_with(self, gap: float, seen_error: float) -> None:
        """Set the gap directly (unit tests with made-up numbers)."""
        self.gap = gap
        self.tolerance = max(self.cfg.tol_gap_fraction * gap, self.cfg.min_tol_fraction * seen_error)

    @torch.no_grad()
    def should_stop(self, step: int, model: nn.Module, changed: int | None = None) -> bool:
        if self.tolerance is None:
            self._calibrate(model)
        e_f, e_n = self._errors(model, step)
        self.history.append(Reading(e_f, e_n, self.gap, self.tolerance, e_n - e_f))
        call = judge_reading(e_f, e_n, self.gap, self.tolerance)
        if call == "worked":
            self.verdict = "already_unseen" if step == 0 else "worked"
        elif call == "overshoot":
            self.verdict = "overshoot"
        else:
            self.idle = self.idle + 1 if changed == 0 else 0
            if self.idle >= self.cfg.patience:
                self.verdict = "stuck"
            elif step >= self.cfg.max_steps:
                self.verdict = "budget"
            else:
                self.verdict = "not_yet"
        return self.verdict in STOPPING

    @property
    def says_worked(self) -> bool:
        """The yes/no the app shows (FR11) and E6 compares with the judge."""
        return self.verdict in ("worked", "already_unseen")
