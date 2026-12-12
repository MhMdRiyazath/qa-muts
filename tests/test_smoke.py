"""End-to-end smoke test on a tiny synthetic slice: data -> model -> train -> quantize -> check."""
import pytest
import torch

from qamuts import config
from qamuts.checker import mse
from qamuts.data import make_windows, synthetic_series
from qamuts.models import DLinear
from qamuts.quantizer import Quantizer


def test_end_to_end_smoke():
    torch.manual_seed(0)
    cfg = config.TaskConfig(lookback=48, horizon=12)
    x, y = make_windows(synthetic_series(400), cfg.lookback, cfg.horizon, stride=4)
    model = DLinear(cfg.lookback, cfg.horizon)
    opt = torch.optim.Adam(model.parameters(), lr=1e-2)
    for _ in range(100):
        opt.zero_grad()
        torch.mean((model(x) - y) ** 2).backward()
        opt.step()
    base = mse(model, x, y)
    q8 = mse(Quantizer(bits=8).quantize_model(model), x, y)
    assert base < 0.5                      # it learned something
    assert abs(q8 - base) < 0.05           # INT8 stays close to full precision


def test_quantizer_uses_integer_grid():
    w = torch.randn(4, 16)
    q, s = Quantizer(bits=4).quantize_tensor(w)
    assert q.min() >= -8 and q.max() <= 7
    assert torch.equal(q, q.round())


def test_data_dir_comes_from_env(monkeypatch, tmp_path):
    monkeypatch.delenv(config.DATA_ENV, raising=False)
    with pytest.raises(EnvironmentError):
        config.data_dir()
    monkeypatch.setenv(config.DATA_ENV, str(tmp_path))
    assert config.data_dir() == tmp_path
