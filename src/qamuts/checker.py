"""Checker: measures whether forgetting worked and what it cost (FR8).

Everything here is a measurement, nothing here changes a model. What it reports for one model:

forget_score     error on the forget data divided by the retrained judge's error on the same windows
                 (1.0 = behaves like a model that never saw them; the pass band is 0.8 to 1.2).
kept_ratio       error on kept validation data after forgetting divided by the error of the same
                 quantized model before forgetting (must stay at most 1.10).
mia_*_auc        membership-inference attack: can an attacker tell forget windows from never-seen windows
                 by the model's error? 0.5 = cannot, 1.0 = always. Two attacks: per window, and per customer
                 (average the error over a customer's windows).
test_error       error on kept test windows.
changed_integers how many integer weights differ from before; changed_pct is that as a share of all of them.
seconds, peak_mb time and extra memory of the forget request.

The judge enters only as plain numbers handed in by the evaluation code (C3).
"""
from __future__ import annotations

import threading
import time
from dataclasses import dataclass

import numpy as np
import psutil
import torch
from torch import nn

from .data import ElectricitySplits
from .quantizer import qlayers, snapshot_q


# --------------------------------------------------------------------------- errors
@torch.no_grad()
def window_errors(model: nn.Module, x: torch.Tensor, y: torch.Tensor, batch: int = 4096) -> np.ndarray:
    """Mean squared error of each window separately."""
    model.eval()
    out = [((model(x[i:i + batch]) - y[i:i + batch]) ** 2).mean(dim=1) for i in range(0, len(x), batch)]
    return torch.cat(out).numpy()


def mse(model: nn.Module, x: torch.Tensor, y: torch.Tensor) -> float:
    return float(window_errors(model, x, y).mean())


# --------------------------------------------------------------------------- the metrics
def forget_score(error_forget: float, judge_error_forget: float) -> float:
    return error_forget / judge_error_forget


def kept_error_ratio(error_after: float, error_before: float) -> float:
    return error_after / error_before


def mia_auc(member_errors: np.ndarray, nonmember_errors: np.ndarray) -> float:
    """Attack AUC: the attacker says 'member' when the error is LOW. Equals the chance that a random member
    has a lower error than a random non-member (ties count half). 0.5 = no better than guessing."""
    m, n = len(member_errors), len(nonmember_errors)
    ranks = np.concatenate([member_errors, nonmember_errors])
    order = ranks.argsort(kind="mergesort")
    r = np.empty(len(ranks))
    r[order] = np.arange(1, len(ranks) + 1)
    for v in np.unique(ranks):                      # average the ranks of tied values
        tie = ranks == v
        if tie.sum() > 1:
            r[tie] = r[tie].mean()
    u = r[m:].sum() - n * (n + 1) / 2               # how often a non-member error ranks above a member error
    return float(u / (m * n))


def customer_mia_auc(err_a: np.ndarray, cust_a: np.ndarray, err_b: np.ndarray, cust_b: np.ndarray) -> float:
    """Same attack, but on each customer's average error (matches 'forget a customer')."""
    mean = lambda e, c: np.array([e[c == k].mean() for k in np.unique(c)])
    return mia_auc(mean(err_a, cust_a), mean(err_b, cust_b))


def count_changed(before: dict[str, torch.Tensor], model: nn.Module) -> tuple[int, int]:
    """(integers that differ from the snapshot, total integers)."""
    changed = total = 0
    for name, layer in qlayers(model).items():
        changed += int((layer.q != before[name]).sum().item())
        total += layer.q.numel()
    return changed, total


class Cost:
    """Time and extra memory of a block of code: `with Cost() as c: ...` then c.seconds, c.peak_mb.

    Memory = the highest resident memory of the process during the block minus what it was at the start
    (sampled every 5 ms), plus CUDA's peak allocation when a GPU is used."""

    def __enter__(self):
        self._proc = psutil.Process()
        self._base = self._peak = self._proc.memory_info().rss
        self._stop = threading.Event()
        self._thread = threading.Thread(target=self._watch, daemon=True)
        if torch.cuda.is_available():
            torch.cuda.reset_peak_memory_stats()
        self._t0 = time.perf_counter()
        self._thread.start()
        return self

    def _watch(self):
        while not self._stop.is_set():
            self._peak = max(self._peak, self._proc.memory_info().rss)
            time.sleep(0.005)

    def __exit__(self, *exc):
        self.seconds = time.perf_counter() - self._t0
        self._stop.set()
        self._thread.join()
        self._peak = max(self._peak, self._proc.memory_info().rss)
        self.peak_mb = (self._peak - self._base) / 2 ** 20
        if torch.cuda.is_available():
            self.peak_mb = max(self.peak_mb, torch.cuda.max_memory_allocated() / 2 ** 20)
        return False


# --------------------------------------------------------------------------- the data the checker looks at
@dataclass
class Windows:
    x: torch.Tensor
    y: torch.Tensor
    customer: np.ndarray


@dataclass
class EvalData:
    forget: Windows        # training-period windows of the forget customers
    never_seen: Windows    # training-period windows of never-seen customers (same time block, never trained on)
    kept_val: Windows
    kept_test: Windows


def _sample(ws, max_windows: int | None, seed: int) -> Windows:
    n = len(ws)
    rng = np.random.default_rng(seed)
    idx = np.sort(rng.choice(n, size=max_windows, replace=False)) if max_windows and n > max_windows else np.arange(n)
    x, y = ws.get(idx)
    return Windows(x, y, ws.customer_of(idx))


def build_eval_data(splits: ElectricitySplits, max_windows: int | None = 2000, seed: int = 0) -> EvalData:
    """Fixed samples of each group, so every method is judged on exactly the same windows."""
    return EvalData(forget=_sample(splits.windows("forget", "train"), max_windows, seed),
                    never_seen=_sample(splits.windows("never_seen", "train"), max_windows, seed + 1),
                    kept_val=_sample(splits.windows("kept", "val"), max_windows, seed + 2),
                    kept_test=_sample(splits.windows("kept", "test"), max_windows, seed + 3))


def membership_aucs(model: nn.Module, data: EvalData) -> dict[str, float]:
    f, n = data.forget, data.never_seen
    ef, en = window_errors(model, f.x, f.y), window_errors(model, n.x, n.y)
    return {"mia_window_auc": mia_auc(ef, en), "mia_customer_auc": customer_mia_auc(ef, f.customer, en, n.customer)}


class Checker:
    """Measures one model against fixed data. `judge` holds the retrained model's numbers (forget_error,
    mia_window_auc, mia_customer_auc) as plain floats, or None while no judge exists yet."""

    def __init__(self, data: EvalData, judge: dict[str, float] | None = None):
        self.data, self.judge = data, judge
        self.kept_error_before: float | None = None

    def set_before(self, model: nn.Module) -> float:
        """Record the kept-data error of the model BEFORE forgetting (the denominator of kept_ratio)."""
        self.kept_error_before = mse(model, self.data.kept_val.x, self.data.kept_val.y)
        return self.kept_error_before

    def measure(self, model: nn.Module, q_before: dict[str, torch.Tensor] | None = None, cost: Cost | None = None) -> dict:
        d = self.data
        out = {"forget_error": mse(model, d.forget.x, d.forget.y),
               "kept_error": mse(model, d.kept_val.x, d.kept_val.y),
               "test_error": mse(model, d.kept_test.x, d.kept_test.y)}
        out.update(membership_aucs(model, d))
        if self.judge:
            out["forget_score"] = forget_score(out["forget_error"], self.judge["forget_error"])
            out["mia_window_gap"] = out["mia_window_auc"] - self.judge["mia_window_auc"]
            out["mia_customer_gap"] = out["mia_customer_auc"] - self.judge["mia_customer_auc"]
        if self.kept_error_before:
            out["kept_ratio"] = kept_error_ratio(out["kept_error"], self.kept_error_before)
        if q_before is not None:
            out["changed_integers"], total = count_changed(q_before, model)
            out["changed_pct"] = 100.0 * out["changed_integers"] / total
        if cost is not None:
            out["seconds"], out["peak_mb"] = cost.seconds, cost.peak_mb
        return out


__all__ = ["Checker", "Cost", "EvalData", "Windows", "build_eval_data", "mse", "window_errors", "forget_score",
           "kept_error_ratio", "mia_auc", "customer_mia_auc", "count_changed", "membership_aucs", "snapshot_q"]
