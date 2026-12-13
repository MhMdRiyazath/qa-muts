"""FR2: the three models have the right shapes and beat "repeat yesterday" on the test period."""
import os

import pytest
import torch

from qamuts import config
from qamuts.data import ElectricitySplits, load_electricity, synthetic_hourly
from qamuts.models import MODEL_NAMES, build_model, repeat_yesterday
from qamuts.train import train_on_splits


@pytest.mark.parametrize("name", MODEL_NAMES)
def test_output_shape(name):
    m = build_model(name, 168, 24)
    assert m(torch.randn(5, 168)).shape == (5, 24)


def test_unknown_model_is_refused():
    with pytest.raises(ValueError):
        build_model("lstm", 48, 24)


def test_repeat_yesterday_is_the_last_day():
    x = torch.arange(48.).repeat(2, 1)
    assert torch.equal(repeat_yesterday(x, 24), x[:, -24:])


def test_attention_uses_plain_linear_layers():
    """The quantizer can only reach nn.Linear, so PatchTST must not hide weights elsewhere."""
    m = build_model("patchtst", 168, 24)
    hidden = [n for n, p in m.named_parameters() if p.dim() == 2 and not n.endswith(("weight",)) and "pos" not in n]
    assert not hidden


def _beats_yesterday(splits, name, seed=0):
    torch.manual_seed(seed)
    model = train_on_splits(build_model(name, splits.task.lookback, splits.task.horizon), splits,
                            max_windows=6000, epochs=8, seed=seed)
    x, y = splits.windows("kept", "test", stride=3).all(max_windows=3000)
    with torch.no_grad():
        err = torch.mean((model(x) - y) ** 2).item()
    naive = torch.mean((repeat_yesterday(x, splits.task.horizon) - y) ** 2).item()
    return err, naive


@pytest.mark.parametrize("name", MODEL_NAMES)
def test_beats_repeat_yesterday_on_synthetic_data(name):
    task = config.TaskConfig(lookback=48, horizon=24)
    splits = ElectricitySplits(synthetic_hourly(n_clients=30, n_hours=3000), task=task, forget=1)
    err, naive = _beats_yesterday(splits, name)
    assert err < naive, (err, naive)


@pytest.mark.skipif(not os.environ.get(config.DATA_ENV), reason="needs the real dataset in QAMUTS_DATA_DIR")
@pytest.mark.parametrize("name", MODEL_NAMES)
def test_beats_repeat_yesterday_on_a_real_electricity_slice(name):
    splits = ElectricitySplits(load_electricity(), forget=1, max_clients=40, max_hours=8000, seed=0)
    err, naive = _beats_yesterday(splits, name)
    print(f"{name}: model {err:.4f}  repeat-yesterday {naive:.4f}")
    assert err < naive, (err, naive)


def test_customer_id_code_is_used_by_every_model():
    import torch
    from qamuts.models import MODEL_NAMES, build_model
    for name in MODEL_NAMES:
        torch.manual_seed(0)
        m = build_model(name, 48, 24, id_dim=8)
        x = torch.randn(4, 48 + 8)
        y2 = x.clone(); y2[:, 48:] += 1.0                      # change only the ID code
        assert m(x).shape == (4, 24) and not torch.allclose(m(x), m(y2))
