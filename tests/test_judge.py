"""MUTS-25 / E3 / C3: the retrained judge is trained without the forget data, stored privately, and only
numbers leave it. MUTS-29 / E5: the quantization quality check."""
import mlflow
import pytest
import torch

from qamuts import config, judge, quality, tracking
from qamuts.checker import build_eval_data
from qamuts.data import ElectricitySplits, synthetic_hourly
from qamuts.experiment import Cell, Settings, Workbench, all_cells

TASK = config.TaskConfig(lookback=48, horizon=24)
SET = Settings(train_windows=1500, epochs=3, eval_windows=300)


@pytest.fixture(scope="module")
def world():
    splits = ElectricitySplits(synthetic_hourly(n_clients=30, n_hours=3000), task=TASK, forget=1, seed=0)
    return splits, build_eval_data(splits, SET.eval_windows), Workbench(splits, SET)


def test_there_are_27_distinct_cells():
    cells = all_cells()
    assert len(cells) == 27 and len({c.key() for c in cells}) == 27


def test_retraining_uses_kept_customers_only(world, monkeypatch):
    splits, _, _ = world
    seen = []
    real = judge.sample_windows
    monkeypatch.setattr(judge, "sample_windows", lambda sets, n, seed: (seen.extend(sets), real(sets, n, seed))[1])
    judge.retrain_fp("dlinear", splits, SET)
    used = {int(c) for ws in seen for c in ws.clients}
    assert used == set(splits.partition.kept.tolist())
    assert not used & set(splits.partition.forget.tolist()) and not used & set(splits.partition.never_seen.tolist())


def test_judge_gives_numbers_and_stores_the_model_privately(world, tmp_path, monkeypatch):
    splits, data, _ = world
    monkeypatch.setenv(judge.JUDGE_ENV, str(tmp_path / "private"))
    cell = Cell("dlinear", "channel", 8)
    nums = judge.build_judge(cell, splits, SET, data)
    assert isinstance(nums, judge.JudgeNumbers)
    assert all(isinstance(v, float) for v in nums.for_checker().values())
    assert 0.0 <= nums.mia_window_auc <= 1.0 and nums.test_error > 0
    path = judge.judge_path(cell, splits, SET.seed)
    assert path.exists() and path.parent == tmp_path / "private"
    with pytest.raises(PermissionError):                       # loading outside evaluation mode is refused
        judge.load_judge_state(cell, splits, SET.seed)
    with judge.evaluation_mode():
        state = judge.load_judge_state(cell, splits, SET.seed)
    assert state["trend.q"].dtype == torch.int8                # the stored judge is quantized: no float weights
    with pytest.raises(PermissionError):                       # and the permission ends with the block
        judge.load_judge_state(cell, splits, SET.seed)


def test_judge_is_not_in_the_mlflow_store(world, tmp_path, monkeypatch):
    splits, data, _ = world
    monkeypatch.setenv(judge.JUDGE_ENV, str(tmp_path / "private"))
    judge.build_judge(Cell("mlp", "tensor", 6), splits, SET, data)
    store = tmp_path / "mlflow"
    with tracking.start_run({"x": 1}, seed=0, store=store):
        pass
    assert not list(store.rglob("*.pt"))


def test_judge_numbers_go_to_mlflow(world, tmp_path):
    splits, data, _ = world
    cell = Cell("mlp", "channel", 8)
    nums = judge.build_judge(cell, splits, SET, data, save=False)
    with tracking.start_run({"x": 1}, seed=0, store=tmp_path) as run:
        judge.log_judge(cell, nums)
    m = mlflow.get_run(run.info.run_id).data.metrics
    assert m[f"judge.test_error.{cell.key()}"] == pytest.approx(nums.test_error)
    assert m[f"judge.mia_customer_auc.{cell.key()}"] == pytest.approx(nums.mia_customer_auc)


def test_forget_score_is_defined_with_the_judge(world):
    from qamuts.checker import Checker
    splits, data, wb = world
    cell = Cell("dlinear", "channel", 8)
    nums = judge.build_judge(cell, splits, SET, data, save=False)
    out = Checker(data, nums.for_checker()).measure(wb.quantized(cell))
    assert out["forget_score"] == pytest.approx(out["forget_error"] / nums.forget_error)


# ---- E5 quantization quality ----
def test_e5_limits_are_the_pre_written_rule():
    assert quality.E5_LIMITS == {8: 1.05, 6: 1.10, 4: 1.25}


def test_quality_rows_cover_all_cells_and_flag_failures(world):
    _, data, wb = world
    rows = quality.quality_rows(wb, data)
    assert len(rows) == 27
    for r in rows:
        assert r["ratio"] == pytest.approx(r["q_test_error"] / r["fp_test_error"])
        assert r["sound"] == (r["ratio"] <= quality.E5_LIMITS[r["bits"]])
    int8 = [r for r in rows if r["bits"] == 8]
    assert all(r["sound"] for r in int8)                       # INT8 must be sound on this easy data
    bad = dict(rows[0], ratio=9.0, sound=False)
    assert quality.flagged([rows[1], bad]) == [bad]


def test_quality_goes_to_mlflow(world, tmp_path):
    _, data, wb = world
    rows = quality.quality_rows(wb, data, all_cells()[:3])
    with tracking.start_run({"x": 1}, seed=0, store=tmp_path) as run:
        quality.log_quality(rows)
    m = mlflow.get_run(run.info.run_id).data.metrics
    assert f"e5.ratio.{rows[0]['cell']}" in m and "e5.cells_flagged" in m
