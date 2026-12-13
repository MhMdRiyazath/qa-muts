"""MUTS-27 / E1: the problem check machinery and its pre-written pass rule."""
import pytest

from qamuts import config, problem_check as pc
from qamuts.data import ElectricitySplits, synthetic_hourly
from qamuts.experiment import Cell, Settings

TASK = config.TaskConfig(lookback=48, horizon=24)
SET = Settings(train_windows=1200, epochs=2, eval_windows=200)


def test_pass_rule_matches_the_pre_written_numbers():
    assert pc.FORGET_BAND == (0.8, 1.2) and pc.KEPT_RATIO_MAX == 1.10 and pc.CELLS_NEEDED == 18
    ok = {"forget_score": 1.0, "kept_ratio": 1.0}
    assert pc.cell_passes(ok)
    assert pc.cell_passes({"forget_score": 0.8, "kept_ratio": 1.10}) and pc.cell_passes({"forget_score": 1.2, "kept_ratio": 1.0})
    assert not pc.cell_passes({"forget_score": 0.79, "kept_ratio": 1.0})
    assert not pc.cell_passes({"forget_score": 1.21, "kept_ratio": 1.0})
    assert not pc.cell_passes({"forget_score": 1.0, "kept_ratio": 1.11})


def test_gap_is_confirmed_only_if_every_old_method_misses_the_bar():
    row = lambda name, passed, n: [{"method": name, "passed": i < passed, "changed_pct": 1.0, "forget_score": 1.0,
                                    "kept_ratio": 1.0} for i in range(n)]
    low = pc.summarise(row("a", 17, 27) + row("b", 3, 27) + row("do_nothing", 27, 27))
    assert pc.gap_confirmed(low)                              # the control is not an old method
    high = pc.summarise(row("a", 18, 27) + row("b", 3, 27))
    assert not pc.gap_confirmed(high)


def test_problem_check_runs_and_every_write_is_an_apply_step(monkeypatch, tmp_path):
    splits = ElectricitySplits(synthetic_hourly(n_clients=20, n_hours=3000), task=TASK, forget=1)
    monkeypatch.setattr(pc, "make_splits", lambda s: splits)
    cells = [Cell("dlinear", "channel", 8), Cell("dlinear", "tensor", 4)]
    rows = pc.problem_check(SET, cells, ["zerolabel", "maxloss"], log=True, store=tmp_path)
    assert len(rows) == 2 * 3                                 # 2 cells x (do_nothing + 2 methods)
    for r in rows:
        assert r["writes_to_q"] == r["apply_calls"]
        assert {"forget_score", "kept_ratio", "mia_window_auc", "mia_customer_auc", "changed_pct", "passed"} <= set(r)
    nothing = [r for r in rows if r["method"] == "do_nothing"]
    assert all(r["changed_integers"] == 0 and r["kept_ratio"] == pytest.approx(1.0) for r in nothing)
    assert all(r["rounding"] == "nearest" for r in rows)


def _row(cell, method, score, passed):
    return {"cell": cell, "method": method, "forget_score": score, "passed": passed, "changed_pct": 0.0, "kept_ratio": 1.0}


def test_amendment_a1_only_cells_where_do_nothing_fails_count():
    rows = [_row("a", "do_nothing", 1.0, True), _row("a", "old", 1.0, True),      # nothing to forget in a
            _row("b", "do_nothing", 2.0, False), _row("b", "old", 2.0, False)]     # something to forget in b
    assert pc.labelled_cells(rows) == {"b"}
    assert pc.gap_confirmed_labelled(rows) is True        # the old method fails the only labelled cell
    only_a = [r for r in rows if r["cell"] == "a"]
    assert pc.gap_confirmed_labelled(only_a) is None      # a alone: nothing to forget


def test_amendment_a1_no_labelled_cell_means_nothing_to_forget():
    rows = [_row("a", "do_nothing", 1.0, True), _row("a", "old", 1.0, True)]
    assert pc.gap_confirmed_labelled(rows) is None
