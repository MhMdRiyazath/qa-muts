"""FR7 / FR4: the seven old methods run through the same quantized model and apply_step, nothing else."""
import numpy as np
import pytest
import torch

from qamuts import config, unlearner
from qamuts.checker import mse
from qamuts.data import ElectricitySplits, synthetic_hourly
from qamuts.models import build_model
from qamuts.quantizer import Quantizer, assert_no_float_weights, qlayers
from qamuts.train import train_on_splits
from qamuts.unlearner import BASELINES, make_request

TASK = config.TaskConfig(lookback=48, horizon=24)


@pytest.fixture(scope="module")
def world():
    splits = ElectricitySplits(synthetic_hourly(n_clients=20, n_hours=3000), task=TASK, forget=1)
    fp = train_on_splits(build_model("dlinear", 48, 24), splits, max_windows=1500, epochs=3)
    return splits, fp, make_request(splits, 300)


def fresh(fp, bits=8):
    return Quantizer(bits, "channel").quantize_model(fp)


def test_there_are_exactly_the_seven_old_methods():
    assert set(BASELINES) == {"randlabel", "zerolabel", "noisylabel", "maxloss", "ts_unlearn_dual",
                              "gaussian_amnesiac", "blindspot"}


def test_the_method_name_is_one_constant():
    assert unlearner.METHOD_NAME == "GRIT"


def test_request_has_forget_and_kept_windows_only(world):
    splits, _, req = world
    assert req.forget_x.shape[1] == 48 and req.forget_y.shape[1] == 24 and len(req.kept_x) > 0
    # the forget windows are the forget customers' training windows: they match the stored series
    ws = splits.windows("forget", "train")
    assert len(req.forget_x) <= len(ws)


@pytest.mark.parametrize("rounding", ["nearest", "stochastic"])
@pytest.mark.parametrize("name", sorted(BASELINES))
def test_every_method_changes_q_only_through_apply_step(world, name, rounding):
    _, fp, req = world
    model = fresh(fp, bits=6)
    scales = {n: l.scale.clone() for n, l in qlayers(model).items()}
    versions = {n: l.q._version for n, l in qlayers(model).items()}
    res = BASELINES[name](rounding=rounding, steps=6, lr=0.05, seed=1).unlearn(model, req)
    writes = sum(l.q._version - versions[n] for n, l in qlayers(model).items())
    assert writes == res.apply_calls > 0                      # every write was an apply_step call, none hidden
    assert all(torch.equal(l.scale, scales[n]) for n, l in qlayers(model).items())   # scales never change
    assert_no_float_weights(model)                            # still a clean quantized model afterwards
    assert all(l._w is None and not l._capture for l in qlayers(model).values())
    assert res.changed_total >= 0


def test_float_exceptions_are_declared_openly():
    declared = {n for n, c in BASELINES.items() if c.float_exceptions}
    assert declared == {"gaussian_amnesiac", "blindspot"}


def test_blindspots_competent_teacher_is_integer_only(world):
    _, fp, req = world
    m = BASELINES["blindspot"](steps=2)
    m.unlearn(fresh(fp), req)
    assert_no_float_weights(m.competent)                      # no float copy of the original is kept


def test_core_gap_small_updates_vanish_under_nearest_but_not_stochastic(world):
    _, fp, req = world
    tiny = 1e-4
    near = BASELINES["zerolabel"](rounding="nearest", steps=10, lr=tiny).unlearn(fresh(fp, 4), req)
    stoch = BASELINES["zerolabel"](rounding="stochastic", steps=10, lr=tiny).unlearn(fresh(fp, 4), req)
    assert near.changed_total == 0
    assert stoch.changed_total > 0


def test_maxloss_raises_the_forget_error_at_int8(world):
    _, fp, req = world
    model = fresh(fp, 8)
    before = mse(model, req.forget_x, req.forget_y)
    BASELINES["maxloss"](rounding="stochastic", steps=15, lr=0.2).unlearn(model, req)
    assert mse(model, req.forget_x, req.forget_y) > before


def test_a_method_run_is_repeatable_with_its_seed(world):
    _, fp, req = world
    a, b = fresh(fp, 4), fresh(fp, 4)
    BASELINES["noisylabel"](rounding="stochastic", steps=5, lr=0.3, seed=3).unlearn(a, req)
    BASELINES["noisylabel"](rounding="stochastic", steps=5, lr=0.3, seed=3).unlearn(b, req)
    assert all(torch.equal(qlayers(a)[n].q, qlayers(b)[n].q) for n in qlayers(a))
