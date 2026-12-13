"""MUTS-19 / FR1: the splits are right, and no window ever crosses a split."""
import itertools
import os

import numpy as np
import pytest

from qamuts import config
from qamuts.data import GROUPS, PERIODS, ElectricitySplits, load_electricity, synthetic_hourly

TASK = config.TaskConfig(lookback=48, horizon=12)


@pytest.fixture(scope="module")
def splits():
    return ElectricitySplits(synthetic_hourly(n_clients=30, n_hours=3000), task=TASK, forget=2, seed=1)


def test_periods_are_in_order_with_a_gap(splits):
    p = splits.periods
    assert p["train"][1] + splits.gap <= p["val"][0]
    assert p["val"][1] + splits.gap <= p["test"][0]
    assert splits.gap == TASK.lookback + TASK.horizon


def test_no_window_crosses_a_split(splits):
    """Every window, in every group and period, lies completely inside its own block."""
    owner = np.full(splits.values.shape[1], -1)          # which block each hour belongs to (-1 = gap)
    for k, p in enumerate(PERIODS):
        owner[splits.periods[p][0]:splits.periods[p][1]] = k
    for g, k in itertools.product(GROUPS, range(len(PERIODS))):
        ws = splits.windows(g, PERIODS[k], stride=7)
        assert len(ws) > 0
        _, first, stop = ws.spans()
        a, b = splits.periods[PERIODS[k]]
        assert first.min() >= a and stop.max() <= b
        for f, s in zip(first, stop):                     # brute force: every hour of the window is in block k
            assert (owner[f:s] == k).all()


def test_customer_groups_are_separate_and_complete(splits):
    f, k, n = splits.partition.forget, splits.partition.kept, splits.partition.never_seen
    assert not set(f) & set(k) and not set(f) & set(n) and not set(k) & set(n)
    assert len(f) + len(k) + len(n) == len(splits.client_ids)
    assert len(f) == 2


def test_training_data_is_forget_plus_kept_and_never_seen_stays_out(splits):
    kept, forget = splits.training_windows(stride=5)
    used = set(kept.clients) | set(forget.clients)
    assert not used & set(splits.partition.never_seen)
    assert set(forget.clients) == set(splits.partition.forget)
    assert not set(kept.clients) & set(forget.clients)


def test_window_content_is_history_then_next_hours(splits):
    ws = splits.windows("kept", "val", stride=3)
    idx = np.array([0, 5, len(ws) - 1])
    x, y = ws.get(idx)
    client, first, _ = ws.spans(idx)
    for i in range(3):
        series = splits.values[client[i]]
        assert np.allclose(x[i].numpy(), series[first[i]:first[i] + TASK.lookback])
        assert np.allclose(y[i].numpy(), series[first[i] + TASK.lookback:first[i] + TASK.lookback + TASK.horizon])
    assert x.shape == (3, TASK.lookback) and y.shape == (3, TASK.horizon)


def test_scaling_uses_only_the_training_block(splits):
    a, b = splits.periods["train"]
    train_part = splits.values[:, a:b]
    assert np.allclose(train_part.mean(axis=1), 0, atol=1e-4)
    assert np.allclose(train_part.std(axis=1), 1, atol=1e-3)


def test_with_forget_changes_only_the_forget_set(splits):
    names = [splits.client_ids[i] for i in splits.partition.kept[:3]]
    other = splits.with_forget(names)
    assert set(other.partition.forget) == set(splits.partition.kept[:3])
    assert np.array_equal(other.partition.never_seen, splits.partition.never_seen)
    never_name = splits.client_ids[splits.partition.never_seen[0]]
    with pytest.raises(ValueError):
        splits.with_forget([never_name])


def test_forget_can_be_named_and_sizes_are_reported(splits):
    name = splits.client_ids[splits.partition.kept[0]]
    s = ElectricitySplits(synthetic_hourly(n_clients=30, n_hours=3000), task=TASK, forget=[name], seed=1)
    assert [s.client_ids[i] for i in s.partition.forget] == [name]
    sizes = s.sizes(stride=5)
    assert sizes["customers_forget"] == 1 and sizes["windows_forget_train"] > 0
    assert sizes["gap_hours"] == 60 and "windows_never_seen_test" in sizes


def test_late_starting_customers_are_dropped():
    df = synthetic_hourly(n_clients=10, n_hours=3000)
    df.iloc[:2500, 0] = 0.0                      # customer 0 only starts near the end
    s = ElectricitySplits(df, task=TASK, forget=1)
    assert s.dropped == 1 and "MT_001" not in s.client_ids


def test_too_short_series_is_refused():
    with pytest.raises(ValueError):
        ElectricitySplits(synthetic_hourly(n_clients=10, n_hours=400), task=TASK, forget=1)


@pytest.mark.skipif(not os.environ.get(config.DATA_ENV), reason="needs the real dataset in QAMUTS_DATA_DIR")
def test_real_electricity_loads_and_splits():
    df = load_electricity()
    assert df.shape[1] == 370 and df.index[0] == df.index.min() and str(df.index[0].date()) == "2012-01-01"
    s = ElectricitySplits(df, forget=1, max_clients=30, max_hours=6000)
    assert len(s.client_ids) == 30
    sizes = s.sizes(stride=24)
    assert sizes["windows_forget_train"] > 0 and sizes["gap_hours"] == 192


def test_window_carries_the_customer_id_code_when_asked():
    import torch
    from qamuts import config
    s = ElectricitySplits(synthetic_hourly(n_clients=12, n_hours=3000), task=config.TaskConfig(lookback=48, horizon=24, id_dim=6), forget=1)
    ws = s.windows("kept", "train")
    x, y = ws.get(np.array([0, len(ws) - 1]))
    assert x.shape == (2, 48 + 6) and y.shape == (2, 24)
    assert not torch.equal(x[0, 48:], x[1, 48:])               # different customers, different codes
    assert torch.equal(x[0, 48:], torch.from_numpy(s.codes[ws.customer_of(np.array([0]))[0]]))
