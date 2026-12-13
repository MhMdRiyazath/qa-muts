"""FR3, C1, C4: the quantizer stores real integers plus a fixed scale, and no float weight is left."""
import copy
import io

import pytest
import torch
from torch import nn

from qamuts.models import build_model
from qamuts.quantizer import (BITS, TECHNIQUES, QLinear, Quantizer, assert_no_float_weights, float_weight_violations,
                              int_range, qlayers)

LOOK, HOR = 48, 24


@pytest.mark.parametrize("bits,expected", [(8, (-128, 127)), (6, (-32, 31)), (4, (-8, 7))])
def test_integer_range_per_bit_width(bits, expected):
    assert int_range(bits) == expected


def test_nearest_rounding_exact_example():
    w = torch.tensor([[1.0, -1.0, 0.6, 0.0, 0.2]])
    q, s = Quantizer(bits=4, technique="channel").quantize_tensor(w)
    assert torch.allclose(s, torch.tensor([[1 / 7]]))
    assert q.tolist() == [[7, -7, 4, 0, 1]]          # 0.6*7 = 4.2 rounds to 4, 0.2*7 = 1.4 rounds to 1
    assert q.dtype == torch.int8


@pytest.mark.parametrize("bits", BITS)
@pytest.mark.parametrize("technique", TECHNIQUES)
def test_values_stay_inside_the_bit_width_and_error_is_half_a_step(bits, technique):
    torch.manual_seed(0)
    w = torch.randn(16, 64)
    w[0, 0] = 25.0                                   # an outlier, so clipping matters
    quant = Quantizer(bits, technique)
    q, s = quant.quantize_tensor(w)
    lo, hi = int_range(bits)
    assert q.min() >= lo and q.max() <= hi
    inside = (w / s).abs() <= quant.qmax            # elements not clipped away
    err = (q.float() * s - w).abs()
    assert (err[inside] <= s.expand_as(w)[inside] / 2 + 1e-6).all()


def test_scale_shapes_per_technique():
    w = torch.randn(8, 20)
    assert Quantizer(8, "channel").quantize_tensor(w)[1].shape == (8, 1)
    assert Quantizer(8, "clip").quantize_tensor(w)[1].shape == (8, 1)
    assert Quantizer(8, "tensor").quantize_tensor(w)[1].shape == (1, 1)


def test_clip_technique_clamps_outliers_and_gives_finer_steps():
    w = torch.cat([torch.linspace(-0.1, 0.1, 199), torch.tensor([10.0])]).reshape(1, -1)
    q_clip, s_clip = Quantizer(4, "clip").quantize_tensor(w)
    q_chan, s_chan = Quantizer(4, "channel").quantize_tensor(w)
    assert q_clip[0, -1] == 7                        # the outlier is clamped to the top integer
    assert s_clip < s_chan                           # clipping gives a finer step for ordinary weights


@pytest.mark.parametrize("name", ["dlinear", "mlp", "patchtst"])
@pytest.mark.parametrize("bits,technique", [(8, "channel"), (6, "tensor"), (4, "clip")])
def test_quantized_model_has_no_float_weights(name, bits, technique):
    fp = build_model(name, LOOK, HOR)
    qm = Quantizer(bits, technique).quantize_model(fp)
    assert_no_float_weights(qm)
    assert len(qlayers(qm)) > 0
    assert not any(isinstance(m, nn.Linear) for m in qm.modules())
    for layer in qlayers(qm).values():
        assert layer.q.dtype == torch.int8 and not hasattr(layer, "weight")


def test_saved_file_has_no_float_weight_for_quantized_layers():
    qm = Quantizer(8, "channel").quantize_model(build_model("patchtst", LOOK, HOR))
    buf = io.BytesIO()
    torch.save(qm.state_dict(), buf)
    buf.seek(0)
    saved = torch.load(buf)
    layer_names = set(qlayers(qm))
    for key, t in saved.items():
        if "." not in key:                          # the position table: float, frozen, stated openly (NFR4)
            continue
        owner, part = key.rsplit(".", 1)
        if owner in layer_names:
            assert part in ("q", "scale", "bias")
            assert t.dtype == torch.int8 if part == "q" else t.is_floating_point()
    assert not [k for k in saved if k.endswith(".weight") and k.rsplit(".", 1)[0] in layer_names]


def test_the_checker_of_float_weights_catches_cheating():
    fp = build_model("mlp", LOOK, HOR)
    assert float_weight_violations(fp)                                   # a float model is not clean
    qm = Quantizer(8, "channel").quantize_model(fp)
    first = next(iter(qlayers(qm).values()))
    qm.register_buffer("hidden_copy", first.dequantized().clone())       # a hidden float copy of a weight matrix
    assert any("hidden_copy" in p for p in float_weight_violations(qm))


def test_inplace_quantizing_frees_the_float_weights():
    fp = build_model("dlinear", LOOK, HOR)
    out = Quantizer(8, "channel").quantize_model(fp, inplace=True)
    assert out is fp
    assert_no_float_weights(fp)                                          # the original object now holds integers only


def test_copy_leaves_the_float_model_alone():
    fp = build_model("dlinear", LOOK, HOR)
    Quantizer(8, "channel").quantize_model(fp)
    assert isinstance(fp.trend, nn.Linear)


def test_other_float_parts_are_frozen():
    qm = Quantizer(8, "channel").quantize_model(build_model("patchtst", LOOK, HOR))
    assert all(not p.requires_grad for p in qm.parameters())


def test_q_cannot_be_assigned_directly():
    layer = qlayers(Quantizer(8).quantize_model(build_model("mlp", LOOK, HOR)))["net.0"]
    with pytest.raises(RuntimeError):
        layer.q = layer.q.clone()


@pytest.mark.parametrize("name", ["dlinear", "mlp", "patchtst"])
@pytest.mark.parametrize("technique", TECHNIQUES)
def test_integer_forward_matches_a_dequantized_float_forward(name, technique):
    """Parity (tolerance 1e-6, fixed before the run): the integer layer gives the same output as an
    ordinary float model whose weights were set to q * scale."""
    torch.manual_seed(1)
    fp = build_model(name, LOOK, HOR)
    qm = Quantizer(4, technique).quantize_model(fp)
    ref = copy.deepcopy(fp)                                              # a separate float model, built in the test
    layers = qlayers(qm)
    for n, m in ref.named_modules():
        if isinstance(m, nn.Linear):
            m.weight.data = (layers[n].q.float() * layers[n].scale).clone()
    x = torch.randn(32, LOOK)
    assert (qm(x) - ref(x)).abs().max().item() < 1e-6


def test_int8_is_close_to_full_precision():
    torch.manual_seed(2)
    fp = build_model("mlp", LOOK, HOR)
    x = torch.randn(64, LOOK)
    qm = Quantizer(8, "channel").quantize_model(fp)
    assert (qm(x) - fp(x)).abs().max().item() < 0.05


def test_bad_arguments_are_refused():
    with pytest.raises(ValueError):
        Quantizer(5)
    with pytest.raises(ValueError):
        Quantizer(8, "magic")
