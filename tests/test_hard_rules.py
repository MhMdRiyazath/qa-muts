"""MUTS-23: tests that FAIL if someone breaks a hard rule.

C1  the model being made to forget has no full-precision copy (memory, saved files, optimiser state)
C2  no unlearning path retrains from scratch
C3  the retrained judge is used only as the judge: methods, controller and the forget request never see it

The static checks cover every module in the package, so a method or app module added later (GRIT, the app)
is checked automatically the day it appears.
"""
import ast
import gc
import io
from pathlib import Path

import pytest
import torch

import qamuts
from qamuts import config, controller, judge, tracking, train, unlearner
from qamuts.controller import Controller, build_control_data
from qamuts.data import ElectricitySplits, synthetic_hourly
from qamuts.models import MLP, build_model
from qamuts.quantizer import Quantizer, assert_no_float_weights, float_weight_violations, qlayers
from qamuts.train import train_on_splits
from qamuts.grit import Grit
from qamuts.unlearner import BASELINES as _OLD, make_request

BASELINES = {**_OLD, Grit.name: Grit}          # the new method is held to the same hard rules as the old ones

SRC = Path(qamuts.__file__).parent
TASK = config.TaskConfig(lookback=48, horizon=24)

# Modules that are EVALUATION code: they may build, store and read the judge (numbers) and train models.
EVALUATION = {"judge.py", "problem_check.py", "quality.py", "runner.py"}
# Modules that may train a model: full-precision training, the workbench, and the evaluation code above.
MAY_TRAIN = EVALUATION | {"train.py", "experiment.py"}
TRAINING_NAMES = {"train_fp", "train_on_splits", "retrain_fp", "build_judge"}
JUDGE_MODULE = {"judge"}          # importing the module is what is forbidden outside evaluation code
JUDGE_NAMES = {"JudgeNumbers", "load_judge_state", "build_judge", "retrain_fp", "evaluation_mode",
               "judge_dir", "JUDGE_ENV", "log_judge"}      # (a plain `judge` dict of numbers handed to the checker is fine)


# ---- tiny static scanners (themselves tested below) ---------------------------------------------------------
def imported_names(source: str) -> set[str]:
    """Every module or name an import statement brings in."""
    found = set()
    for node in ast.walk(ast.parse(source)):
        if isinstance(node, ast.Import):
            for a in node.names:
                found.update(a.name.split("."))
        elif isinstance(node, ast.ImportFrom):
            found.update((node.module or "").split("."))
            found.update(a.name for a in node.names)
    return found


def used_names(source: str) -> set[str]:
    """Every plain name and attribute name that appears in the code."""
    out = set()
    for node in ast.walk(ast.parse(source)):
        if isinstance(node, ast.Name):
            out.add(node.id)
        elif isinstance(node, ast.Attribute):
            out.add(node.attr)
    return out


def modules(exclude: set[str]) -> list[Path]:
    return sorted(p for p in SRC.glob("*.py") if p.name not in exclude)


def test_the_scanners_catch_what_they_should():
    assert "judge" in imported_names("from .judge import JudgeNumbers")
    assert "judge" in imported_names("from . import judge")
    assert "judge" in imported_names("import qamuts.judge as j")
    assert "train_fp" in used_names("def f(m):\n    return train.train_fp(m)")
    assert "Adam" in used_names("opt = torch.optim.Adam(p)")
    assert "judge" not in imported_names("from .updater import Updater")


# ---- C3: the judge is only for evaluation -------------------------------------------------------------------
@pytest.mark.parametrize("path", modules(EVALUATION), ids=lambda p: p.name)
def test_c3_only_evaluation_code_can_reach_the_judge(path):
    src = path.read_text(encoding="utf-8")
    assert not imported_names(src) & (JUDGE_MODULE | JUDGE_NAMES), f"{path.name} imports the judge (C3)"
    assert not used_names(src) & JUDGE_NAMES, f"{path.name} uses judge names (C3)"


def test_c3_methods_and_controller_take_no_judge_input():
    import inspect
    assert list(inspect.signature(unlearner.Unlearner.unlearn).parameters) == ["self", "model", "req"]
    assert set(unlearner.ForgetRequest.__dataclass_fields__) == {"forget_x", "forget_y", "kept_x", "kept_y"}
    assert set(controller.ControlData.__dataclass_fields__) == {
        "forget_x", "forget_y", "never_x", "never_y", "kept_seen_x", "kept_seen_y", "kept_unseen_x", "kept_unseen_y",
        "forget_val_x", "forget_val_y", "never_val_x", "never_val_y"}      # own-customer target: windows only, never the judge


def test_c3_the_judge_folder_is_not_in_the_model_store(monkeypatch, tmp_path):
    monkeypatch.delenv(judge.JUDGE_ENV, raising=False)
    monkeypatch.delenv(tracking.MLFLOW_ENV, raising=False)
    j, m = judge.judge_dir().resolve(), tracking.mlflow_dir().resolve()
    assert j != m and m not in j.parents and j not in m.parents


def test_c3_loading_the_judge_needs_evaluation_mode(tmp_path):
    from qamuts.experiment import Cell
    splits = ElectricitySplits(synthetic_hourly(n_clients=12, n_hours=3000), task=TASK, forget=1)
    with pytest.raises(PermissionError):
        judge.load_judge_state(Cell("mlp", "channel", 8), splits, 0, tmp_path)


# ---- C2: nothing in an unlearning path trains --------------------------------------------------------------
@pytest.mark.parametrize("path", modules(MAY_TRAIN), ids=lambda p: p.name)
def test_c2_no_unlearning_module_calls_a_training_routine(path):
    src = path.read_text(encoding="utf-8")
    assert not used_names(src) & TRAINING_NAMES, f"{path.name} refers to a training routine (C2)"
    assert not imported_names(src) & {"train", "optim"}, f"{path.name} imports training or an optimiser (C2)"
    assert not used_names(src) & {"Adam", "SGD", "AdamW", "RMSprop", "Optimizer"}, f"{path.name} builds an optimiser (C2)"


@pytest.fixture(scope="module")
def world():
    splits = ElectricitySplits(synthetic_hourly(n_clients=20, n_hours=3000), task=TASK, forget=1)
    fp = train_on_splits(build_model("dlinear", 48, 24), splits, max_windows=1200, epochs=2)
    return splits, fp, make_request(splits, 200), build_control_data(splits, 200)


def make_forgetting_model(fp, bits=6):
    """A quantized model with the float weights FREED (inplace): the model that will be made to forget."""
    import copy
    return Quantizer(bits, "channel").quantize_model(copy.deepcopy(fp), inplace=True)


class Boom(Exception):
    pass


def forbid(monkeypatch, *targets):
    for obj, name in targets:
        monkeypatch.setattr(obj, name, lambda *a, **k: (_ for _ in ()).throw(Boom(name)))


@pytest.mark.parametrize("name", sorted(BASELINES))
def test_c2_and_c3_running_a_method_never_trains_and_never_touches_the_judge(world, monkeypatch, name):
    _, fp, req, ctl = world
    forbid(monkeypatch, (train, "train_fp"), (train, "train_on_splits"), (judge, "retrain_fp"), (judge, "build_judge"),
           (judge, "load_judge_state"), (torch.optim, "Adam"), (torch.optim, "SGD"), (torch.optim, "AdamW"))
    model = make_forgetting_model(fp)
    c = Controller(ctl)
    c.should_stop(0, model)
    res = BASELINES[name](rounding="stochastic", steps=4, lr=0.05).unlearn(model, req)
    c.should_stop(res.steps, model, res.changed_total)
    assert res.apply_calls > 0


# ---- C1: no full-precision copy of the model being made to forget --------------------------------------------
def live_float_matrices(shapes: set[tuple]) -> list[tuple]:
    """Float 2-D tensors alive in memory whose shape equals the shape of an integer weight matrix."""
    gc.collect()
    return [tuple(o.shape) for o in gc.get_objects()
            if isinstance(o, torch.Tensor) and o.is_floating_point() and o.dim() == 2 and tuple(o.shape) in shapes]


def test_c1_no_float_copy_in_memory_while_a_method_runs():
    # A world with its own fresh objects, so the float training model can really be freed.
    splits = ElectricitySplits(synthetic_hourly(n_clients=20, n_hours=3000), task=TASK, forget=1)
    req = make_request(splits, 150)                                  # 150 rows: no clash with the weight shapes
    fp = train_on_splits(MLP(48, 24, hidden=37), splits, max_windows=900, epochs=1)   # odd size 37: no clash with other tests
    model = Quantizer(6, "channel").quantize_model(fp, inplace=True)  # the float weights are freed here
    del fp
    shapes = {tuple(l.q.shape) for l in qlayers(model).values()}
    assert live_float_matrices(shapes) == []                          # before the request
    seen = []

    class Spy(unlearner.ZeroLabel):                                   # look at memory in the middle of a run
        def loss(self, m, f, k):
            seen.append(live_float_matrices(shapes))
            return super().loss(m, f, k)

    Spy(rounding="stochastic", steps=3, lr=0.05).unlearn(model, req)
    assert seen and all(s == [] for s in seen), seen                  # during the request, before every gradient pass
    assert live_float_matrices(shapes) == []                          # and after


def test_c1_the_memory_scan_would_catch_a_hidden_copy():
    model = Quantizer(8, "channel").quantize_model(build_model("dlinear", 48, 24), inplace=True)
    hidden = qlayers(model)["trend"].dequantized().clone()            # somebody keeps q * scale around
    shapes = {tuple(l.q.shape) for l in qlayers(model).values()}
    assert live_float_matrices(shapes)
    del hidden


@pytest.mark.parametrize("name", sorted(BASELINES))
def test_c1_saved_model_and_optimiser_state_hold_no_float_weights_after_forgetting(world, name):
    _, fp, req, _ = world
    model = make_forgetting_model(fp, bits=4)
    BASELINES[name](rounding="stochastic", steps=4, lr=0.05).unlearn(model, req)
    buf = io.BytesIO()
    torch.save(model.state_dict(), buf)                               # the file that would be written to disk
    buf.seek(0)
    saved = torch.load(buf)
    q_shapes = {tuple(l.q.shape) for l in qlayers(model).values()}
    floats = [k for k, t in saved.items() if t.is_floating_point() and t.dim() == 2 and tuple(t.shape) in q_shapes]
    assert floats == [], floats
    assert assert_no_float_weights(model) is None
    # no optimiser exists anywhere (so no momentum or second-moment copy of a weight)
    gc.collect()
    assert not [o for o in gc.get_objects() if isinstance(o, torch.optim.Optimizer)]


def test_c1_declared_float_exceptions_are_the_only_float_parts():
    exceptions = {n: c.float_exceptions for n, c in BASELINES.items() if c.float_exceptions}
    assert set(exceptions) == {"gaussian_amnesiac", "blindspot"}
    assert all(exceptions.values())
