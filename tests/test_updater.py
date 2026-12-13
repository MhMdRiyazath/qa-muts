"""FR4: apply_step is the ONLY way q changes; it rounds, clamps, keeps the scale and counts exactly."""
import re
from pathlib import Path

import pytest
import torch

import qamuts
from qamuts.checker import count_changed
from qamuts.models import build_model
from qamuts.quantizer import QLinear, Quantizer, qlayers, snapshot_q
from qamuts.updater import Updater, apply_step


def layer_of(q_values, bits=8, scale=1.0):
    q = torch.tensor(q_values, dtype=torch.int8)
    return QLinear(q, torch.full((q.shape[0], 1), float(scale)), None, bits, "channel")


def test_nearest_rounding_and_exact_changed_count():
    layer = layer_of([[0, 0, 0, 0]])
    n = apply_step(layer, torch.tensor([[1.4, -1.6, 0.4, 2.5]]), "nearest")
    assert layer.q.tolist() == [[1, -2, 0, 2]]          # 2.5 rounds to even, 0.4 rounds to 0
    assert n == 3


def test_updates_smaller_than_half_a_step_do_nothing_under_nearest():
    """Core gap 2 in one test."""
    layer = layer_of([[3, -2, 5]], bits=4, scale=0.1)
    assert apply_step(layer, torch.full((1, 3), 0.04), "nearest") == 0
    assert layer.q.tolist() == [[3, -2, 5]]


def test_clamping_to_the_bit_width():
    layer = layer_of([[7, -8, 0]], bits=4)
    n = apply_step(layer, torch.tensor([[5.0, -3.0, 100.0]]), "nearest")
    assert layer.q.tolist() == [[7, -8, 7]]             # INT4 range is -8..7
    assert n == 1                                       # only the last integer moved


def test_scale_is_never_changed():
    layer = layer_of([[1, 2, 3]], scale=0.37)
    before = layer.scale.clone()
    apply_step(layer, torch.randn(1, 3), "stochastic")
    apply_step(layer, torch.randn(1, 3), "nearest")
    assert torch.equal(layer.scale, before)


def test_stochastic_rounding_keeps_small_updates_on_average():
    layer = layer_of([[0] * 20000], bits=4, scale=1.0)
    gen = torch.Generator().manual_seed(0)
    n = apply_step(layer, torch.full((1, 20000), 0.3), "stochastic", gen)
    assert abs(n / 20000 - 0.3) < 0.015                 # about 30% of integers move one step
    assert abs(layer.q.float().mean().item() - 0.3) < 0.015
    assert set(layer.q.unique().tolist()) <= {0, 1}


def test_stochastic_rounding_is_repeatable_with_a_seed():
    a, b = layer_of([[0] * 100]), layer_of([[0] * 100])
    apply_step(a, torch.full((1, 100), 0.5), "stochastic", torch.Generator().manual_seed(7))
    apply_step(b, torch.full((1, 100), 0.5), "stochastic", torch.Generator().manual_seed(7))
    assert torch.equal(a.q, b.q)


def test_one_apply_step_is_one_write():
    layer = layer_of([[0, 0]])
    v = layer.q._version
    apply_step(layer, torch.tensor([[1.0, 0.0]]))
    apply_step(layer, torch.tensor([[0.0, 0.0]]))
    assert layer.q._version == v + 2


def test_unknown_rounding_is_refused():
    with pytest.raises(ValueError):
        apply_step(layer_of([[0]]), torch.zeros(1, 1), "up")


def test_updater_step_reduces_loss_and_counts_match_the_difference():
    torch.manual_seed(0)
    qm = Quantizer(8, "channel").quantize_model(build_model("dlinear", 48, 24))
    x, y = torch.randn(64, 48), torch.randn(64, 24)
    loss_fn = lambda m: torch.mean((m(x) - y) ** 2)
    before = snapshot_q(qm)
    up = Updater(qm, "nearest")
    loss0, changed = up.step(loss_fn, lr=0.05)
    assert changed > 0
    assert changed == count_changed(before, qm)[0]      # one step: each integer moves at most once
    assert loss_fn(qm).item() < loss0
    assert up.calls == len(qlayers(qm)) and up.changed_total == changed


def test_updater_keeps_no_float_weight_around():
    qm = Quantizer(8, "channel").quantize_model(build_model("dlinear", 48, 24))
    x, y = torch.randn(8, 48), torch.randn(8, 24)
    Updater(qm).step(lambda m: torch.mean((m(x) - y) ** 2), lr=0.1)
    assert all(l._w is None and not l._capture for l in qlayers(qm).values())
    from qamuts.quantizer import assert_no_float_weights
    assert_no_float_weights(qm)


# ---- "a test fails if any method writes q some other way" -------------------------------------------------
WRITE_PATTERNS = [r"\.q\s*=[^=]", r"\.q\.data", r"\.q\.(copy_|add_|sub_|mul_|div_|zero_|fill_|clamp_|set_|index_|masked_|scatter_)",
                  r"\.q\s*\[[^\]]*\]\s*[-+*/]?=[^=]", r"\.q\s*[-+*/]=", r"_buffers\[\s*['\"]q['\"]\s*\]", r"\bq\.copy_"]
ALLOWED = {"updater.py", "quantizer.py"}      # quantizer builds q once; updater.apply_step is the one writer


def offending_lines(source: str) -> list[str]:
    return [line.strip() for line in source.splitlines()
            if not line.strip().startswith("#") and any(re.search(p, line) for p in WRITE_PATTERNS)]


def test_the_scanner_catches_writes_to_q():
    for bad in ["layer.q = x", "layer.q.data = x", "layer.q.add_(1)", "layer.q[0, 0] = 3", "layer.q += 1",
                "m._buffers['q'] = t", "layer.q.copy_(t)"]:
        assert offending_lines(bad), bad
    assert not offending_lines("changed = (layer.q != before).sum()")      # reading q is fine


def test_no_code_outside_the_updater_writes_q():
    root = Path(qamuts.__file__).parent
    bad = {}
    for path in root.glob("*.py"):
        if path.name in ALLOWED:
            continue
        lines = offending_lines(path.read_text(encoding="utf-8"))
        if lines:
            bad[path.name] = lines
    assert not bad, f"these files write q without apply_step: {bad}"


def test_only_updater_has_the_single_in_place_write():
    src = (Path(qamuts.__file__).parent / "updater.py").read_text(encoding="utf-8")
    assert len(re.findall(r"\.q\.copy_\(", src)) == 1
