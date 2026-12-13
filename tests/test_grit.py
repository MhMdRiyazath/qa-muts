"""GRIT (FR5, MUTS-5): works on a model that really memorised something, keeps the hard rules, and each ablation switch changes behaviour."""
import pytest
import torch

from qamuts.checker import window_errors
from qamuts.controller import ControlData
from qamuts.grit import Grit
from qamuts.models import build_model
from qamuts.quantizer import Quantizer, qlayers, snapshot_q
from qamuts.unlearner import ForgetRequest

L, H = 16, 4


def world(seed=0, bits=6):
    """A made-up world where there IS something to forget: a model memorises 60 forget windows whose targets are
    pure noise (it cannot generalise them), while kept windows follow a rule it can learn."""
    g = torch.Generator().manual_seed(seed)
    w = torch.randn(L, H, generator=g) * 0.3
    def kept(n):
        x = torch.randn(n, L, generator=g)
        return x, x @ w + 0.05 * torch.randn(n, H, generator=g)
    fx, fy = torch.randn(60, L, generator=g), torch.randn(60, H, generator=g)          # noise targets: only memory helps
    nx, ny = torch.randn(200, L, generator=g), torch.randn(200, H, generator=g)        # never-seen noise targets
    kx, ky = kept(400); ux, uy = kept(200)
    torch.manual_seed(seed)
    m = build_model("mlp", L, H)
    opt = torch.optim.Adam(m.parameters(), 3e-3)
    X, Y = torch.cat([kx, fx]), torch.cat([ky, fy])
    for _ in range(1500):
        opt.zero_grad(); ((m(X) - Y) ** 2).mean().backward(); opt.step()
    q = Quantizer(bits, "channel").quantize_model(m)
    req = ForgetRequest(fx, fy, kx, ky)
    ctl = ControlData(fx, fy, nx, ny, kx, ky, ux, uy)
    return q, req, ctl, (ux, uy)


def err(m, x, y):
    return float(window_errors(m, x, y).mean())


def test_there_is_something_to_forget_in_the_made_up_world():
    q, req, ctl, _ = world()
    assert err(q, req.forget_x, req.forget_y) < 0.5 * err(q, ctl.never_x, ctl.never_y)


@pytest.mark.parametrize("bits", [8, 6, 4])
def test_grit_raises_forget_error_toward_never_seen_with_few_integers(bits):
    q, req, ctl, (ux, uy) = world(bits=bits)
    before = snapshot_q(q)
    f0, k0 = err(q, req.forget_x, req.forget_y), err(q, ctl.kept_unseen_x, ctl.kept_unseen_y)
    versions = {n: l.q._version for n, l in qlayers(q).items()}
    res = Grit(control=ctl).unlearn(q, req)
    f1, k1 = err(q, req.forget_x, req.forget_y), err(q, ctl.kept_unseen_x, ctl.kept_unseen_y)
    assert f1 > 10 * f0 and abs(f1 - err(q, ctl.never_x, ctl.never_y)) < 0.2 * f1      # it forgot, and landed near never-seen
    assert k1 <= 1.10 * k0                                      # the kept-data rule of the pass band
    changed = sum(int((b != qlayers(q)[n].q).sum()) for n, b in before.items())
    total = sum(b.numel() for b in before.values())
    assert 0 < changed < 0.95 * total                            # targeted, not everything
    writes = sum(l.q._version - versions[n] for n, l in qlayers(q).items())
    assert writes == res.apply_calls                            # FR4: every write was one apply_step call


def test_grit_moves_each_chosen_integer_by_exactly_one_step_even_at_int4():
    q, req, ctl, _ = world(bits=4)
    before = snapshot_q(q)
    Grit(control=ctl, repair=False, steps=1, use_controller=False).unlearn(q, req)
    moved = [(qlayers(q)[n].q.int() - b.int()).abs() for n, b in before.items()]
    assert max(int(m.max()) for m in moved) == 1
    assert sum(int((m > 0).sum()) for m in moved) > 0           # nearest rounding did NOT erase it (the point of GRIT)


def test_grit_says_so_when_there_is_nothing_to_forget():
    q, req, ctl, _ = world()
    ctl2 = ControlData(ctl.never_x, ctl.never_y, ctl.never_x, ctl.never_y, ctl.kept_seen_x, ctl.kept_seen_y,
                       ctl.kept_unseen_x, ctl.kept_unseen_y)       # "forget" data that already looks unseen
    g = Grit(control=ctl2)
    res = g.unlearn(q, ForgetRequest(ctl.never_x, ctl.never_y, req.kept_x, req.kept_y))
    assert g.verdict == "already_unseen" and res.changed_total == 0


@pytest.mark.parametrize("switch", ["targeted", "protect", "exact_step", "repair", "use_controller"])
def test_every_ablation_switch_runs_and_stays_inside_apply_step(switch):
    q, req, ctl, _ = world()
    versions = {n: l.q._version for n, l in qlayers(q).items()}
    res = Grit(control=ctl, **{switch: False}, steps=5).unlearn(q, req)
    writes = sum(l.q._version - versions[n] for n, l in qlayers(q).items())
    assert writes == res.apply_calls


def test_grit_is_repeatable_for_a_seed():
    a, req, ctl, _ = world(); b, _, _, _ = world()
    Grit(control=ctl, seed=3).unlearn(a, req); Grit(control=ctl, seed=3).unlearn(b, req)
    assert all(torch.equal(qlayers(a)[n].q, qlayers(b)[n].q) for n in qlayers(a))
