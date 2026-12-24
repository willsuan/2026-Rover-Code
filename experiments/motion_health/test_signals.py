from dataclasses import replace

import numpy as np
import pytest

from .signals import KINDS, PRIMARY, Perturbations, Past, TIMES, epoch, observe


def fixture(n=12, seed=387):
    rng = np.random.default_rng(seed)
    actions = rng.uniform(-0.8, 0.8, (n, 20, 2)).astype("f4")
    values = rng.uniform(-1, 1, (n, 101, 7)).astype("f4")
    return Past(actions, values, "stub", "fit", 1)


def test_latency_origin_and_missing_tail():
    past = fixture()
    past.validate()
    draw = Perturbations.draw(len(past.actions), 118)
    draw = replace(draw, noise=np.zeros_like(draw.noise))
    for label, offset in (
        ("healthy", 0),
        ("short_delay", 2),
        ("late", 5),
        ("yaw_only", 5),
    ):
        h = observe(past, draw, label)
        wheeltime = TIMES if label == "yaw_only" else TIMES - offset
        np.testing.assert_array_equal(h.encoder, past.rates[:, wheeltime, :6])
        np.testing.assert_array_equal(h.gyro, past.rates[:, TIMES - offset, 6])
    with pytest.raises(ValueError):
        replace(past, rates=past.rates[:, 1:]).validate()


def test_paired_noise_corruption_signs_and_no_mutation():
    n = len(KINDS)
    past = fixture(n)
    before = past.rates.copy()
    draw = Perturbations.draw(n, 391)
    regular = observe(past, draw, "healthy")
    mixed = observe(past, draw, np.arange(n))
    for i, kind in enumerate(KINDS):
        h = observe(past, draw, kind)
        np.testing.assert_array_equal(mixed.encoder[i], h.encoder[i])
        np.testing.assert_array_equal(mixed.gyro[i], h.gyro[i])
        np.testing.assert_array_equal(h.actions, past.actions)
    np.testing.assert_array_equal(before, past.rates)
    d = observe(past, draw, "encoder").encoder - regular.encoder
    assert np.sum(np.max(abs(d), axis=1) > 0) == n
    np.testing.assert_allclose(d[np.arange(n), 7, draw.wheel], draw.offset, atol=5e-7)
    g = observe(past, draw, "bias").gyro - regular.gyro
    np.testing.assert_allclose(
        g, np.broadcast_to(draw.bias[:, None], g.shape), atol=3e-7
    )
    frozen = observe(past, draw, "frozen").gyro - draw.noise[:, :, 6]
    for i, start in enumerate(draw.freeze):
        np.testing.assert_allclose(frozen[i, start:], frozen[i, start - 1], atol=2e-7)


def test_unobservable_cases_cannot_leak_from_the_label():
    d = fixture()
    d.rates.fill(0)
    draw = Perturbations.draw(len(d.rates), 19)
    h = observe(d, draw, "healthy")
    for k in ("reversed", "late", "short_delay", "yaw_only", "frozen"):
        other = observe(d, draw, k)
        np.testing.assert_array_equal(other.encoder, h.encoder)
        np.testing.assert_array_equal(other.gyro, h.gyro)


def test_regenerated_training_cycles_and_invalid_inputs():
    n = 432
    draws = [epoch(n, k, 195) for k in range(len(PRIMARY))]
    assert len(set(row[1] for row in draws)) == len(PRIMARY)
    np.testing.assert_array_equal(
        np.sort([p[0] for p in draws], axis=0),
        np.arange(len(PRIMARY))[:, None].repeat(n, axis=1),
    )
    assert (epoch(n, 0, 195)[0] == draws[0][0]).all()
    a = fixture()
    z = Perturbations.draw(12, 9)
    for invalid in (np.zeros(10, dtype=int), np.full(12, 99), np.zeros(12), "unknown"):
        with pytest.raises(ValueError):
            observe(a, z, invalid)
