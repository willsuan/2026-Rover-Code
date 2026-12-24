"""Core algebra, evidence separation, grouping and numerical export."""

from __future__ import annotations
from dataclasses import replace
from types import SimpleNamespace

import numpy as np
import pytest
from . import data as D, chassis as C, reader as R, kernel as K, metrics as M


def sample(split="fit", vehicle="husky", count=4):
    rng = np.random.default_rng(81)
    n = count * D.ROWS
    q = D.Request(
        vehicle,
        rng.uniform(-5, 5, (n, 2)),
        rng.uniform(-1, 1, n),
        rng.uniform(-4, 4, (n, D.STEPS, 2)),
    )
    result = C.ideal(q)
    return D.Panel("test", split, np.arange(count), q, result, 0)


def fitted(p):
    return C.Identified(p.request.vehicle, 2, np.linspace(-0.05, 0.05, C.SIZE))


def test_partitions():
    total = held = 0
    for name in D.ROBOTS:
        groups = [D.schedule(name, k)[1] for k in D.SPLITS]
        for a, b in ((0, 1), (1, 2), (3, 4)):
            assert groups[b][0] - groups[a][-1] == 3
        total += sum(v.groups for v in D.FILES[name])
        held += len(groups[-1])
        assert groups[-2].tolist() == list(range(24))
    assert total == 1068 and held == 526


def test_step_numbers_alone_can_split_a_trial():
    z = dict(
        calib_step=np.array([0, 0, 0, 0, 1, 1]),
        transitory_state_mask=np.tile([1, 0, 0], 2),
        steady_state_mask=np.tile([0, 1, 1], 2),
    )
    assert D.groups(z).tolist() == [False, True]
    for name in z:
        bad = {k: v.copy() for k, v in z.items()}
        bad[name][2] += 2
        with pytest.raises(ValueError):
            D.groups(bad)


def test_different_table_fails_before_reading_instructions(tmp_path, monkeypatch):
    log = D.FILES["husky"][0]
    p = tmp_path / (log.name + "_dataframe.pkl")
    p.write_bytes(b"0" * log.size)
    monkeypatch.setattr(
        D.pickletools, "genops", lambda _: pytest.fail("unverified data")
    )
    with pytest.raises(ValueError, match="changed"):
        D.columns(tmp_path, log)


@pytest.mark.parametrize(
    "field,bad",
    [("plan", np.nan), ("wheels", np.inf), ("turn", 21), ("wheels", 81), ("plan", 41)],
)
def test_unusable_queries(field, bad):
    q = sample().request
    data = getattr(q, field).copy()
    data.flat[0] = bad
    with pytest.raises(ValueError):
        replace(q, **{field: data})


def test_integration():
    p = np.zeros((3, 40, 3))
    p[0, :, 0] = 2
    p[1, :, 1] = -1
    p[2, :, 0] = np.pi / 2
    p[2, :, 2] = np.pi / 2
    np.testing.assert_allclose(
        C.integrate(p)[:, -1], [[4, 0, 0], [0, -2, 0], [0, 2, np.pi]], atol=1.0e-13
    )


@pytest.mark.parametrize("delay", C.DELAYS)
def test_delay_and_exponential_response(delay):
    target = np.ones((1, 40))
    tau = np.array([[0.23]])
    y = C.response(target, np.zeros(1), tau, delay)
    elapsed = np.maximum(0, np.arange(1, 41) - delay) * D.DT
    truth = elapsed - 0.23 * (1.0 - np.exp(-elapsed / 0.23))
    np.testing.assert_allclose(np.cumsum(y) * D.DT, truth, atol=1.0e-12)
    f = C.response(target, np.ones(1), tau, delay)
    np.testing.assert_allclose(f, target, atol=1.0e-14)


def test_causality_even_with_later_angular_reversal():
    a = sample()
    q = a.request
    t = 18
    changed = q.plan.copy()
    changed[:, t:] *= -1.0
    b = replace(q, plan=changed)
    lag = fitted(a)
    kernel = K.fit(a, lag.predict(q), K.GRID[0])
    for method in (C.ideal, lag.predict, lambda u: kernel.apply(u, lag.predict(u))):
        pred = method(q)
        np.testing.assert_array_equal(pred[:, :t], method(b)[:, :t])
        np.testing.assert_allclose(
            pred[:, :t], method(q.prefix(t)), atol=1.0e-11, rtol=0
        )


def test_no_fit_on_evaluation_outcomes():
    held = sample("shift")
    with pytest.raises(ValueError):
        C.fit(held)
    with pytest.raises(ValueError):
        K.fit(held, held.target, K.ADAPT)
    with pytest.raises(ValueError):
        K.calibrated(held, held.target, held.request, held.target)
    with pytest.raises(ValueError):
        K.choose(sample(), held, fitted(held))
    with pytest.raises(ValueError):
        held.cut(4)


def test_realistic_relative_angles():
    panel = sample()
    path = panel.target.copy()
    path[:, :, 2] += 4 * np.pi
    values = M.samples(panel.request.robot, panel.target, path)
    assert np.max(values) < 1.0e-12
    path[:, -1, 0] += 1
    stats = M.summarize(M.samples(panel.request.robot, panel.target, path))
    assert stats["transition"]["n"] == 4 and stats["steady"]["n"] == 8
    assert stats["all"]["endpoint_m"]["mean"] == pytest.approx(1.0)
    assert stats["all"]["path_m"]["mean"] == pytest.approx(1.0 / 40)
    with pytest.raises(ValueError):
        M.summarize(values[:-1])


def test_small_fit_and_derivative_path():
    t = sample()
    signals = C.Signals.build(t.request)
    w = np.stack([np.zeros(C.SIZE), np.full(C.SIZE, 0.12), np.full(C.SIZE, -0.1)])
    z = signals.velocity(w, 1)
    for i in range(3):
        np.testing.assert_allclose(z[i], signals.velocity(w[i], 1), rtol=1.0e-11)
    lag, loss = C.fit(t)
    assert np.isfinite(loss).all()
    assert M.score(t, lag.predict(t.request)) < 0.03
    other = sample("dev", "warthog")
    with pytest.raises(ValueError):
        lag.predict(other.request)


def test_invalid_shape_before_use():
    with pytest.raises(ValueError):
        R.decode({})
    with pytest.raises(ValueError):
        D.columns(".", SimpleNamespace(name="other"))
    with pytest.raises(ValueError):
        R.mean([], sample().request)


@pytest.mark.parametrize("kind", R.KINDS)
def test_reader_tensor_parity_and_prefix(kind):
    torch = pytest.importorskip("torch")
    from . import train as T

    p = sample()
    q = p.request
    base = fitted(p)
    T.deterministic()
    torch.manual_seed(5)
    net = T.Network()
    assert sum(x.numel() for x in net.parameters()) == 4035
    with torch.inference_mode():
        state = {k: T.encode(w.numpy()) for k, w in net.state_dict().items()}
        result = T.integrate(net(*T.batch(q, base, kind))).numpy()
    check = R.Network(base, kind, R.decode(state))
    ref = check.predict(q)
    np.testing.assert_allclose(ref, result, atol=1.0e-5)
    np.testing.assert_allclose(
        check.predict(q.prefix(11)), ref[:, :11], atol=2.0e-6, rtol=0
    )
    b = q.plan.copy()
    b[:, 11:] = 0
    np.testing.assert_array_equal(
        ref[:, :11], check.predict(replace(q, plan=b))[:, :11]
    )
    rest = replace(q.blind(), plan=np.zeros_like(b))
    assert np.all(check.predict(rest) == 0)
    if kind == "blind":
        np.testing.assert_array_equal(ref, check.predict(q.blind()))
