"""FR8: the checker's numbers on tiny cases where the answer is known."""
import time

import numpy as np
import pytest
import torch
from torch import nn

from qamuts import config
from qamuts.checker import (Checker, Cost, build_eval_data, count_changed, customer_mia_auc, forget_score,
                            kept_error_ratio, membership_aucs, mia_auc, mse, window_errors)
from qamuts.data import ElectricitySplits, synthetic_hourly
from qamuts.models import build_model
from qamuts.quantizer import Quantizer, qlayers, snapshot_q
from qamuts.updater import apply_step


class Zeros(nn.Module):
    """Predicts zero everywhere, so the error is the mean of y squared."""
    def forward(self, x):
        return torch.zeros(len(x), 2)


def test_mse_and_window_errors_on_a_known_case():
    x = torch.zeros(3, 4)
    y = torch.tensor([[1.0, 1.0], [2.0, 2.0], [0.0, 0.0]])
    assert window_errors(Zeros(), x, y).tolist() == [1.0, 4.0, 0.0]
    assert mse(Zeros(), x, y) == pytest.approx(5 / 3)


def test_forget_score_and_kept_ratio():
    assert forget_score(2.0, 2.0) == 1.0           # behaves like the judge
    assert forget_score(1.0, 2.0) == 0.5           # still remembers: error is lower than the judge's
    assert kept_error_ratio(1.1, 1.0) == pytest.approx(1.1)


def test_mia_auc_known_values():
    assert mia_auc(np.array([1., 2.]), np.array([3., 4.])) == 1.0          # members always lower: attacker wins
    assert mia_auc(np.array([3., 4.]), np.array([1., 2.])) == 0.0
    assert mia_auc(np.array([1., 1.]), np.array([1., 1.])) == 0.5          # identical: no better than guessing
    assert mia_auc(np.array([1., 2.]), np.array([1.5, 3.])) == 0.75        # 3 of the 4 pairs favour the attacker
    rng = np.random.default_rng(0)
    assert abs(mia_auc(rng.normal(size=3000), rng.normal(size=3000)) - 0.5) < 0.03


def test_customer_level_attack_averages_per_customer():
    err_a = np.array([1., 3., 1., 3.])            # customers 0 and 1 both average 2.0
    cust_a = np.array([0, 0, 1, 1])
    err_b = np.array([0., 10.])                    # customer 7 averages 5, customer 8 averages 0 ...
    cust_b = np.array([7, 7])
    assert customer_mia_auc(err_a, cust_a, err_b, cust_b) == 1.0           # 2.0 < 5.0 for both members
    err_b2 = np.array([0., 0., 9., 9.])
    assert customer_mia_auc(err_a, cust_a, err_b2, np.array([7, 7, 8, 8])) == 0.5   # one of two non-members is lower


def test_count_changed_matches_apply_step():
    qm = Quantizer(8, "channel").quantize_model(build_model("mlp", 48, 24))
    before = snapshot_q(qm)
    layer = qlayers(qm)["net.0"]
    n = apply_step(layer, torch.where(torch.rand(layer.q.shape) < 0.1, 10 * layer.scale.expand_as(layer.q), torch.zeros(1)))
    changed, total = count_changed(before, qm)
    assert changed == n > 0
    assert total == sum(l.q.numel() for l in qlayers(qm).values())
    assert count_changed(snapshot_q(qm), qm)[0] == 0


def test_cost_measures_time_and_memory():
    with Cost() as c:
        time.sleep(0.25)
        big = torch.ones(60_000_000 // 4)          # about 60 MB, touched so it is really resident
        time.sleep(0.05)
        del big
    assert 0.25 <= c.seconds < 2.0
    assert c.peak_mb > 40


def make_checker():
    task = config.TaskConfig(lookback=48, horizon=24)
    splits = ElectricitySplits(synthetic_hourly(n_clients=30, n_hours=3000), task=task, forget=2, seed=0)
    data = build_eval_data(splits, max_windows=300)
    return splits, data


def test_eval_data_groups_use_the_right_customers():
    splits, data = make_checker()
    assert set(data.forget.customer) == set(splits.partition.forget)
    assert set(data.never_seen.customer) <= set(splits.partition.never_seen)
    assert set(data.kept_val.customer) <= set(splits.partition.kept)
    assert len(data.forget.x) <= 300 and data.forget.x.shape[1] == 48 and data.forget.y.shape[1] == 24


def test_checker_reports_everything():
    torch.manual_seed(0)
    _, data = make_checker()
    qm = Quantizer(8, "channel").quantize_model(build_model("dlinear", 48, 24))
    judge = {"forget_error": 2.0, "mia_window_auc": 0.5, "mia_customer_auc": 0.5}
    chk = Checker(data, judge)
    before = snapshot_q(qm)
    chk.set_before(qm)
    with Cost() as cost:
        layer = qlayers(qm)["trend"]
        n = apply_step(layer, 3 * layer.scale.expand_as(layer.q))      # some integers sit at the clamp and cannot move
    out = chk.measure(qm, before, cost)
    for key in ("forget_error", "forget_score", "kept_error", "kept_ratio", "test_error", "mia_window_auc",
                "mia_customer_auc", "changed_integers", "changed_pct", "seconds", "peak_mb"):
        assert key in out, key
    assert out["forget_score"] == pytest.approx(out["forget_error"] / 2.0)
    assert out["changed_integers"] == n and 0 < out["changed_pct"] <= 100
    assert 0.0 <= out["mia_window_auc"] <= 1.0


def test_kept_ratio_is_one_for_an_unchanged_model():
    _, data = make_checker()
    qm = Quantizer(8, "channel").quantize_model(build_model("mlp", 48, 24))
    chk = Checker(data)
    chk.set_before(qm)
    out = chk.measure(qm, snapshot_q(qm))
    assert out["kept_ratio"] == pytest.approx(1.0) and out["changed_integers"] == 0
    assert "forget_score" not in out                # no judge given, so no forget score is invented
