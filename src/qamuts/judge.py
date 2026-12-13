"""The retrained-from-scratch judge (E3, MUTS-25). EVALUATION CODE ONLY (C3).

Plain-English picture
---------------------
To know what "forgotten" should look like, we train a model that NEVER saw the forget data (same recipe,
same seed, kept customers only) and quantize it the same way as the cell. That model is the judge:
  * forget score = error on the forget data / the judge's error on the same windows
  * the judge's membership-inference AUC is the reference an unlearned model is compared with.
Only plain numbers leave this module (`JudgeNumbers`). The judge MODEL is stored in its own folder, never
in the MLflow model registry the app lists, and loading it needs `evaluation_mode()`. The unlearning
methods, the controller and the app's forget request must never import this module; a test (MUTS-23)
checks that.
"""
from __future__ import annotations

import contextlib
import contextvars
import hashlib
import os
from dataclasses import asdict, dataclass
from pathlib import Path

import mlflow
import torch
from torch import nn

from . import config
from .checker import EvalData, membership_aucs, mse
from .data import ElectricitySplits
from .experiment import Cell, Settings
from .models import build_model
from .quantizer import Quantizer
from .train import sample_windows, train_fp

JUDGE_ENV = "QAMUTS_JUDGE_DIR"
_evaluating: contextvars.ContextVar[bool] = contextvars.ContextVar("qamuts_evaluating", default=False)


@contextlib.contextmanager
def evaluation_mode():
    """Only code inside this block may load a stored judge. Evaluation scripts use it; methods never do."""
    token = _evaluating.set(True)
    try:
        yield
    finally:
        _evaluating.reset(token)


def judge_dir() -> Path:
    return Path(os.environ.get(JUDGE_ENV, config.runs_dir() / "judge"))


@dataclass(frozen=True)
class JudgeNumbers:
    """Everything the rest of the system may know about the judge: numbers only."""
    forget_error: float
    mia_window_auc: float
    mia_customer_auc: float
    test_error: float

    def for_checker(self) -> dict[str, float]:
        return asdict(self)


def forget_set_id(splits: ElectricitySplits) -> str:
    names = ",".join(splits.client_ids[i] for i in splits.partition.forget)
    return hashlib.sha1(names.encode()).hexdigest()[:8]


def judge_path(cell: Cell, splits: ElectricitySplits, seed: int, folder: Path | None = None) -> Path:
    return (folder or judge_dir()) / f"{cell.key()}-s{seed}-f{forget_set_id(splits)}.pt"


def retrain_fp(model_name: str, splits: ElectricitySplits, settings: Settings) -> nn.Module:
    """Train from scratch on KEPT data only: the model that never saw the forget data (C2 allows this for the judge)."""
    torch.manual_seed(settings.seed)
    t = splits.task
    x, y = sample_windows([splits.windows("kept", "train")], settings.train_windows, settings.seed)
    return train_fp(build_model(model_name, t.lookback, t.horizon, t.id_dim), x, y, epochs=settings.epochs, seed=settings.seed)


def build_judge(cell: Cell, splits: ElectricitySplits, settings: Settings, data: EvalData,
                fp_cache: dict[str, nn.Module] | None = None, save: bool = True,
                folder: Path | None = None) -> JudgeNumbers:
    """Retrain, quantize like the cell, measure, store the model privately, return only numbers."""
    cache = fp_cache if fp_cache is not None else {}
    if cell.model not in cache:
        cache[cell.model] = retrain_fp(cell.model, splits, settings)
    qm = Quantizer(cell.bits, cell.technique).quantize_model(cache[cell.model])
    aucs = membership_aucs(qm, data)
    numbers = JudgeNumbers(forget_error=mse(qm, data.forget.x, data.forget.y), test_error=mse(qm, data.kept_test.x, data.kept_test.y),
                           mia_window_auc=aucs["mia_window_auc"], mia_customer_auc=aucs["mia_customer_auc"])
    if save:
        path = judge_path(cell, splits, settings.seed, folder)
        path.parent.mkdir(parents=True, exist_ok=True)
        torch.save(qm.state_dict(), path)
    return numbers


def load_judge_state(cell: Cell, splits: ElectricitySplits, seed: int, folder: Path | None = None) -> dict:
    """Read a stored judge's weights. Refused unless called inside `evaluation_mode()` (C3)."""
    if not _evaluating.get():
        raise PermissionError("The retrained judge may only be loaded by evaluation code (C3).")
    return torch.load(judge_path(cell, splits, seed, folder))


def log_judge(cell: Cell, numbers: JudgeNumbers) -> None:
    """Log the judge's test error and attack AUCs to the active MLflow run (E3)."""
    mlflow.log_metrics({f"judge.{k}.{cell.key()}": v for k, v in numbers.for_checker().items()})
