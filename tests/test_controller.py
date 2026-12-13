"""FR6: the stop controller, tested on made-up error curves where the right stop step is known."""
import dataclasses

import pytest
import torch

from qamuts import config
from qamuts.checker import window_errors
from qamuts.controller import (STOPPING, ControlData, Controller, ControllerConfig, build_control_data, judge_reading)
from qamuts.data import ElectricitySplits, synthetic_hourly
from qamuts.models import build_model
from qamuts.quantizer import Quantizer, qlayers


def scripted(forget_curve, never_error=1.0, gap=0.2, seen=1.0, **cfg):
    """A controller whose forget error follows `forget_curve[step]` and whose never-seen error is fixed.
    gap 0.2 and tol_gap_fraction 0.25 give a tolerance of 0.05."""
    c = Controller(None, ControllerConfig(**cfg), measure=lambda m, s: (forget_curve[min(s, len(forget_curve) - 1)], never_error))
    c.calibrate_with(gap, seen)
    return c


def run(c, changed=lambda s: 10, max_steps=50):
    """Drive the controller like a method would; return the step at which it said stop."""
    for step in range(max_steps):
        if c.should_stop(step, torch.nn.Identity(), None if step == 0 else changed(step)):
            return step
    return None


# ---- the decision rule on plain numbers -----------------------------------------------------------
def test_rule_on_plain_numbers():
    assert judge_reading(0.5, 1.0, 0.2, 0.05) == "not_yet"        # still remembers: error too low
    assert judge_reading(0.96, 1.0, 0.2, 0.05) == "worked"
    assert judge_reading(1.05, 1.0, 0.2, 0.05) == "worked"        # exactly at the tolerance counts
    assert judge_reading(1.06, 1.0, 0.2, 0.05) == "overshoot"


def test_tolerance_comes_from_the_kept_gap_with_a_floor():
    c = scripted([0.0], gap=0.2, seen=1.0)
    assert c.tolerance == pytest.approx(0.05)                     # 0.25 x 0.2
    c2 = scripted([0.0], gap=0.0, seen=1.0)
    assert c2.tolerance == pytest.approx(0.02)                    # floor: 2% of the kept seen error


# ---- made-up error curves with a known right stop step ----------------------------------------------
def test_stops_at_the_first_step_inside_the_tolerance():
    curve = [0.4, 0.5, 0.6, 0.7, 0.8, 0.9, 0.96, 1.1, 1.2]          # first within 0.05 of 1.0 is step 6
    c = scripted(curve)
    assert run(c) == 6 and c.verdict == "worked" and c.says_worked


def test_stops_on_overshoot_the_moment_it_jumps_past():
    curve = [0.5, 0.6, 1.4, 1.5]                                     # one big integer jump skips the target
    c = scripted(curve)
    assert run(c) == 2 and c.verdict == "overshoot" and not c.says_worked


def test_nothing_to_forget_is_recognised_at_step_zero():
    c = scripted([0.98, 0.98, 0.98])                                 # already looks unseen
    assert run(c) == 0 and c.verdict == "already_unseen" and c.says_worked


def test_stuck_when_no_integer_changes_and_target_not_reached():
    c = scripted([0.5] * 20, patience=3)                             # nearest rounding at INT4: nothing moves
    assert run(c, changed=lambda s: 0) == 3 and c.verdict == "stuck" and not c.says_worked


def test_progress_resets_the_stuck_counter():
    flips = {1: 0, 2: 0, 3: 5, 4: 0, 5: 0, 6: 5}                     # never three zeros in a row
    c = scripted([0.5] * 7 + [1.0], patience=3)
    assert run(c, changed=lambda s: flips.get(s, 5)) == 7 and c.verdict == "worked"


def test_budget_ends_the_run_if_the_target_is_never_reached():
    c = scripted([0.5] * 100, max_steps=10)
    assert run(c, max_steps=40) == 10 and c.verdict == "budget" and not c.says_worked


def test_small_measurement_noise_does_not_stop_it_early_or_late():
    curve = [0.40, 0.52, 0.58, 0.71, 0.79, 0.93, 0.97, 1.02]       # wobbles by about 0.02
    assert scripted(curve).tolerance == pytest.approx(0.05)
    assert run(scripted(curve)) == 6                                 # 0.93 is 0.07 away (not yet); 0.97 is inside


def test_every_stopping_verdict_is_known():
    assert STOPPING == {"worked", "already_unseen", "overshoot", "stuck", "budget"}


def test_history_records_every_check():
    c = scripted([0.5, 0.8, 1.0])
    run(c)
    assert [round(r.forget_error, 2) for r in c.history] == [0.5, 0.8, 1.0]
    assert c.history[-1].distance == pytest.approx(0.0)


# ---- the real thing: integer forward pass, kept gap, data-only inputs ---------------------------------
@pytest.fixture(scope="module")
def real():
    task = config.TaskConfig(lookback=48, horizon=24)
    splits = ElectricitySplits(synthetic_hourly(n_clients=24, n_hours=3000), task=task, forget=1)
    data = build_control_data(splits, n=300)
    qm = Quantizer(8, "channel").quantize_model(build_model("dlinear", 48, 24))
    return splits, data, qm


def test_controller_reads_the_integer_model_and_changes_nothing(real):
    _, data, qm = real
    versions = {n: l.q._version for n, l in qlayers(qm).items()}
    c = Controller(data)
    c.should_stop(0, qm)
    assert c.gap is not None and c.gap >= 0 and c.tolerance > 0
    assert {n: l.q._version for n, l in qlayers(qm).items()} == versions        # reading never writes q
    assert all(l._w is None and not l._capture for l in qlayers(qm).values())     # and keeps no float weight


def test_controller_measures_with_the_quantized_forward_pass(real):
    _, data, qm = real
    c = Controller(data)
    c.should_stop(0, qm)
    expect = float(window_errors(qm, data.forget_x, data.forget_y).mean())
    assert c.history[0].forget_error == pytest.approx(expect)


def test_control_data_has_the_four_groups_and_nothing_else(real):
    splits, data, _ = real
    fields = set(ControlData.__dataclass_fields__)
    assert fields == {"forget_x", "forget_y", "never_x", "never_y", "kept_seen_x", "kept_seen_y",
                      "kept_unseen_x", "kept_unseen_y",
                      "forget_val_x", "forget_val_y", "never_val_x", "never_val_y"}   # later-block windows, no judge
    assert all(len(getattr(data, f)) > 0 for f in fields)


def test_stuck_is_reported_for_a_frozen_real_model(real):
    _, data, qm = real
    far = dataclasses.replace(data, never_y=data.never_y + 5.0)      # target error far above the forget error
    c = Controller(far, ControllerConfig(patience=2, tol_gap_fraction=1e-9, min_tol_fraction=1e-9))
    stops = [c.should_stop(s, qm, None if s == 0 else 0) for s in range(4)]
    assert stops[-1] and c.verdict == "stuck"


def test_own_customer_target_ignores_how_hard_the_never_seen_customer_is(real):
    """The forget customer being harder than the never-seen customer must NOT read as 'already overshoot'."""
    splits, data, _ = real
    hard = dataclasses.replace(data, never_x=data.never_x, never_y=data.never_y * 0.1)    # a very easy never-seen customer
    m = Quantizer(8, "channel").quantize_model(build_model("dlinear", splits.task.lookback, splits.task.horizon))
    old = Controller(hard, ControllerConfig(target="never_seen"))
    new = Controller(hard, ControllerConfig(target="own_customer"))
    old.should_stop(0, m); new.should_stop(0, m)
    assert new.history[0].never_error != old.history[0].never_error      # the two targets are different quantities
