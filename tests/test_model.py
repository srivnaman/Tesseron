"""Shapes, parameter counts, operation counts and inference-time steps of the released models."""
import numpy as np
import pytest
import torch

from tesseron.model import Tesseron, TesseronLag, make_batch

MODELS = {  # name: (model, parameters reported in the paper)
    "Tesseron": (lambda: Tesseron(p=16, d=144), 1_517_280),
    "Tesseron-Tiny": (lambda: Tesseron(p=32, d=120), 669_048),
    "patch-32 baseline": (lambda: Tesseron(p=32, d=208), 1_483_312),
    "Tesseron-Lag": (lambda: TesseronLag(), 1_531_909),
}


def contexts(n=2, length=1500, seed=0):
    rng = np.random.default_rng(seed)
    t = np.arange(length)
    return [np.sin(2 * np.pi * t / 24) + 0.1 * rng.standard_normal(length) + 5 for _ in range(n)]


@pytest.mark.parametrize("name", MODELS)
def test_parameter_count(name):
    make, n = MODELS[name]
    assert make().count_parameters() == n


@pytest.mark.parametrize("name", MODELS)
def test_any_horizon_one_pass(name):
    model = MODELS[name][0]().eval()
    b = make_batch(contexts(), model)
    for H in (1, 48, 720, 1024):
        q = model.forecast(b, H)
        assert q.shape == (2, H, 9)
        assert torch.isfinite(q).all() and (q.diff(dim=-1) >= 0).all()   # quantiles do not cross


def top_level_ops(fn):
    from torch.profiler import ProfilerActivity, profile
    fn()
    with profile(activities=[ProfilerActivity.CPU]) as p:
        fn()

    def top(e):
        q = e.cpu_parent
        while q is not None:
            if q.name.startswith("aten::"):
                return False
            q = q.cpu_parent
        return True
    return sum(1 for e in p.events() if e.name.startswith("aten::") and top(e))


@pytest.mark.parametrize("name,ops", [("Tesseron", (171, 180, 192)), ("Tesseron-Tiny", (171, 180, 192)),
                                      ("patch-32 baseline", (171, 180, 192)), ("Tesseron-Lag", (429, 438, 450))])
def test_operation_counts(name, ops):
    """Operations per forecast reported in the paper: single pass, flip equivariance, flip + clamp."""
    model = MODELS[name][0]().eval()
    b = make_batch(contexts(1, 1024), model)
    got = tuple(top_level_ops(lambda: model.forecast(b, 48, flip, clamp))
                for flip, clamp in ((False, False), (True, False), (True, True)))
    assert got == ops


def test_flip_equivariance_matches_two_passes():
    model = Tesseron().eval()
    b = make_batch(contexts(), model)
    neg = make_batch([-c for c in contexts()], model)
    two_pass = 0.5 * (model.predict(b, 48) - model.predict(neg, 48).flip(-1))
    assert torch.allclose(model.forecast(b, 48, flip=True, clamp=False), two_pass, atol=1e-5)


def test_clamp_only_for_nonnegative_contexts():
    model = Tesseron().eval()
    pos = model.forecast(make_batch([np.abs(c) for c in contexts()], model), 48)
    assert (pos >= 0).all()
