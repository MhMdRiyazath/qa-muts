"""Experiment set-up shared by every evaluation: the 27 cells, the development slice, and the workbench.

A *cell* is one model x one quantizer x one bit width. The *workbench* trains each model type once in full
precision (on kept data plus forget data), and hands out a FRESH quantized copy for a cell whenever asked,
so one method's changes never leak into the next run.
"""
from __future__ import annotations

import copy
import itertools
from dataclasses import asdict, dataclass

import torch
from torch import nn

from . import config
from .data import ElectricitySplits, load_electricity
from .models import MODEL_NAMES, build_model
from .quantizer import BITS, TECHNIQUES, Quantizer
from .train import train_on_splits


@dataclass(frozen=True)
class Cell:
    model: str
    technique: str
    bits: int

    def key(self) -> str:
        return f"{self.model}-{self.technique}-int{self.bits}"


def all_cells() -> list[Cell]:
    """The 27 cells of E2: 3 models x 3 quantizers x 3 bit widths."""
    return [Cell(m, t, b) for m, t, b in itertools.product(MODEL_NAMES, TECHNIQUES, BITS)]


@dataclass(frozen=True)
class Settings:
    """How big a run is. The defaults are a SMALL development slice for the laptop; the full evaluation
    (more customers, more hours, more windows, more epochs) runs on Colab later."""
    max_clients: int | None = 40
    max_hours: int | None = 8000
    n_forget: int = 1
    train_windows: int = 6000
    epochs: int = 8
    eval_windows: int = 1500
    seed: int = 0
    id_dim: int = 0             # customer-ID code width (0 = off). 16 was tried on 13 Dec: it did not make the models memorise (see notes)

    def as_config(self) -> dict:
        return asdict(self)


def make_splits(settings: Settings) -> ElectricitySplits:
    return ElectricitySplits(load_electricity(), task=config.TaskConfig(id_dim=settings.id_dim), forget=settings.n_forget, seed=settings.seed,
                             max_clients=settings.max_clients, max_hours=settings.max_hours)


class Workbench:
    """Trains each model type once and gives out fresh quantized copies."""

    def __init__(self, splits: ElectricitySplits, settings: Settings):
        self.splits, self.settings = splits, settings
        self._fp: dict[str, nn.Module] = {}

    def fp_model(self, name: str) -> nn.Module:
        """The trained full-precision model (trained on kept + forget data). Returned as a copy."""
        if name not in self._fp:
            torch.manual_seed(self.settings.seed)
            t = self.splits.task
            self._fp[name] = train_on_splits(build_model(name, t.lookback, t.horizon, t.id_dim), self.splits,
                                             max_windows=self.settings.train_windows,
                                             epochs=self.settings.epochs, seed=self.settings.seed)
        return copy.deepcopy(self._fp[name])

    def quantized(self, cell: Cell) -> nn.Module:
        """A fresh quantized copy of the trained model for this cell."""
        return Quantizer(cell.bits, cell.technique).quantize_model(self.fp_model(cell.model))
