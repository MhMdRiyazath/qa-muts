"""E1 problem check (MUTS-27): do the old methods work on quantized models with nearest rounding?

Judged by the rule written BEFORE the run (docs/pass-rules.md): a cell passes if the forget score is within
0.8 to 1.2 and the kept-data error ratio is at most 1.10. Core gap 2 is confirmed if every old method passes
fewer than 18 of the 27 cells. The `do_nothing` row is a control (E14a), not an old method.
"""
from __future__ import annotations

import mlflow
import torch

from . import tracking
from .checker import Checker, Cost, build_eval_data
from .experiment import Cell, Settings, Workbench, all_cells, make_splits
from .judge import JudgeNumbers, build_judge
from .quantizer import qlayers, snapshot_q
from .controller import build_control_data
from .grit import Grit
from .unlearner import BASELINES, make_request

# ---- the pass rule, fixed before any run (C8). Never edit after seeing results. ----
FORGET_BAND = (0.8, 1.2)
KEPT_RATIO_MAX = 1.10
CELLS_NEEDED = 18            # of 27


def cell_passes(m: dict) -> bool:
    return FORGET_BAND[0] <= m["forget_score"] <= FORGET_BAND[1] and m["kept_ratio"] <= KEPT_RATIO_MAX


def run_one(wb: Workbench, data, judge: JudgeNumbers, cell: Cell, method_name: str, rounding: str, req, seed: int) -> dict:
    """One method on one cell: fresh quantized model, run the method, measure everything."""
    model = wb.quantized(cell)
    chk = Checker(data, judge.for_checker())
    chk.set_before(model)
    before = snapshot_q(model)
    versions = {n: l.q._version for n, l in qlayers(model).items()}
    with Cost() as cost:
        calls = 0
        if method_name != "do_nothing":
            if method_name == Grit.name:             # the new method also gets the controller's data (never the judge, C3)
                res = Grit(rounding=rounding, seed=seed, control=build_control_data(wb.splits, 1000, seed)).unlearn(model, req)
            else:
                res = BASELINES[method_name](rounding=rounding, seed=seed).unlearn(model, req)
            calls = res.apply_calls
    row = chk.measure(model, before, cost)
    # every write to q must be one apply_step call (FR4): the version counters prove it
    row["writes_to_q"] = sum(l.q._version - versions[n] for n, l in qlayers(model).items())
    row["apply_calls"] = calls
    row.update(cell=cell.key(), method=method_name, rounding=rounding, passed=cell_passes(row))
    return row


def problem_check(settings: Settings, cells: list[Cell] | None = None, methods: list[str] | None = None,
                  rounding: str = "nearest", log: bool = True, final: bool = False, store=None) -> list[dict]:
    splits = make_splits(settings)
    wb = Workbench(splits, settings)
    data = build_eval_data(splits, settings.eval_windows, settings.seed)
    req = make_request(splits, settings.eval_windows, settings.seed)
    cells = cells or all_cells()
    methods = ["do_nothing"] + list(methods if methods is not None else BASELINES)
    cache, judges = {}, {}
    rows = []
    ctx = tracking.start_run(settings.as_config() | {"rounding": rounding}, settings.seed, task="MUTS-27", final=final,
                             run_name="E1 problem check", store=store) if log else None
    with (ctx if ctx else _null()):
        for cell in cells:
            judges[cell] = build_judge(cell, splits, settings, data, cache, save=False)
            for name in methods:
                if log:
                    with tracking.start_run({"method": name, "rounding": rounding}, settings.seed, task="MUTS-27",
                                            cell=cell.__dict__, run_name=f"{name} {cell.key()}", nested=True):
                        row = run_one(wb, data, judges[cell], cell, name, rounding, req, settings.seed)
                        mlflow.set_tag("method", name)
                        mlflow.log_metrics({k: float(v) for k, v in row.items() if isinstance(v, (int, float, bool))})
                else:
                    row = run_one(wb, data, judges[cell], cell, name, rounding, req, settings.seed)
                rows.append(row)
        summary = summarise(rows)
        if log:
            for name, s in summary.items():
                mlflow.log_metric(f"e1.cells_passed.{name}", s["cells_passed"])
                mlflow.log_metric(f"e1.mean_changed_pct.{name}", s["mean_changed_pct"])
    return rows


class _null:
    def __enter__(self): return None
    def __exit__(self, *a): return False


def summarise(rows: list[dict]) -> dict[str, dict]:
    out = {}
    for name in dict.fromkeys(r["method"] for r in rows):
        mine = [r for r in rows if r["method"] == name]
        out[name] = {"cells": len(mine), "cells_passed": sum(r["passed"] for r in mine),
                     "mean_changed_pct": sum(r["changed_pct"] for r in mine) / len(mine),
                     "mean_forget_score": sum(r["forget_score"] for r in mine) / len(mine),
                     "mean_kept_ratio": sum(r["kept_ratio"] for r in mine) / len(mine)}
    return out


def gap_confirmed(summary: dict[str, dict], cells_total: int = 27) -> bool:
    """Core gap 2 is confirmed if EVERY old method passes fewer than 18 of 27 cells (scaled if fewer cells ran).
    This is the rule as first written, over ALL cells. See `gap_confirmed_labelled` for amendment A1."""
    need = CELLS_NEEDED * cells_total / 27
    return all(s["cells_passed"] < need for n, s in summary.items() if n != "do_nothing")


# ---- amendment A1 (docs/pass-rules.md): only cells where do-nothing FAILS the forget band have something to forget
def labelled_cells(rows: list[dict]) -> set[str]:
    """Cell keys where the do-nothing model is outside the forget band (so there was something to forget)."""
    return {r["cell"] for r in rows if r["method"] == "do_nothing"
            and not FORGET_BAND[0] <= r["forget_score"] <= FORGET_BAND[1]}


def gap_confirmed_labelled(rows: list[dict]) -> bool | None:
    """Same claim as `gap_confirmed`, judged only on labelled cells, bar scaled in proportion (18/27).
    Returns None when no cell is labelled: 'nothing to forget on this data', neither a pass nor a fail."""
    keep = labelled_cells(rows)
    if not keep:
        return None
    sub = [r for r in rows if r["cell"] in keep]
    return gap_confirmed(summarise(sub), cells_total=len(keep))
