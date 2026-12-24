from dataclasses import replace
from types import SimpleNamespace

import numpy as np
import pytest
from terrain_forecast import preview as p, observer
from rover_replay.records import canonical, parse

from . import dataset as d, evidence as e, corpus


def example(n=7):
    field = np.zeros(p.SHAPE, np.float32)
    field[1] = 1
    locations = np.zeros((n, 20, 3), np.float32)
    locations[:, :, 0] = np.linspace(0.06, 1.2, 20)
    plans = np.full((n, 20, 2), 0.6, np.float32)
    return field, plans, locations, np.zeros_like(locations), locations[:, -1].copy()


def test_body_coordinates_and_90_degree_turn():
    field, _, x, _, _ = example(1)
    field[0] = (np.arange(p.ROWS)[:, None] + 0.5) * p.RES + p.Y_MIN
    patch, px = e.stencil(field, x)
    np.testing.assert_allclose(px, x[:, :, :1] + e.front()[:, 0], atol=2e-7)
    np.testing.assert_allclose(
        patch[0, 5, 0, 1, :, 0], 0.366 + np.array(e.LATERAL), atol=2e-7
    )
    np.testing.assert_allclose(
        patch[0, 5, 1, 1, :, 0], -0.366 - np.array(e.LATERAL), atol=2e-7
    )
    x[:, :, 0] = 1.5
    x[:, :, 2] = np.pi / 2
    patch, px = e.stencil(field, x)
    np.testing.assert_allclose(px[0, 0], 1.5 - e.front()[:, 1], atol=2e-7)
    np.testing.assert_allclose(patch[0, 0, :, 1, 2, 0], e.front()[:, 0], atol=2e-7)


def test_support_held_when_plane_or_either_side_is_missing():
    field, *args = example()
    seen = e.encode(field, *args, True)
    assert seen.supported.all() and np.all(seen.coverage == 1)
    field[1, p.ROWS // 2 :] = 0
    one = e.encode(field, *args, True)
    assert not one.supported.any() and not one.coverage.any()
    field[1] = 0
    absent = e.encode(field, *args, False)
    assert not absent.supported.any() and not absent.scores[:, 0].any()
    assert not np.array_equal(seen.timeline, absent.timeline)
    assert (
        replace(seen, coverage=np.full(7, e.MIN_SEEN, np.float32))
        .validate()
        .supported.all()
    )
    with pytest.raises(ValueError):
        replace(seen, observed=False).validate()


def test_robust_peaks_and_extensions():
    field, plans, x, _, _ = example(2)
    patch, px = e.stencil(field, x)
    patch[0, 5, 1, 1, 1:3, 0] = 0.14
    patch[1, 5, 0, 1, 1:4, 0] = 0.14
    scores, coverage = e.pool(patch, px, x, plans)
    np.testing.assert_allclose(scores[:, 0], [0, 1.4])
    np.testing.assert_allclose(scores[:, 1], [0, 0])
    np.testing.assert_allclose(coverage, [1, 1])
    patch[1, 5, 0, 1, 2, 1] = 0
    assert e.pool(patch, px, x, plans)[0][1, 0] == 0
    with pytest.raises(ValueError):
        e.stencil(field, x[:, 1:])


def test_signed_dynamics_reflect_between_sides_and_reject_invalid_inputs():
    field, plans, x, twist, z = example(2)
    plans[:, :, 1] = 0.2
    twist[:] = (0.55, -0.02, 0.3)
    x[:, :, 1:] = (0.1, -0.4)
    t = e.encode(field, plans, x, twist, z, True)
    np.testing.assert_allclose(
        t.timeline[0, 0, 0, -8:], [0.6, 0.2, 0.55, -0.02, 0.3, 0.06, 0.1, -0.4]
    )
    np.testing.assert_allclose(
        t.timeline[0, 0, 1, -8:], [0.2, 0.6, 0.55, 0.02, -0.3, 0.06, -0.1, 0.4]
    )
    for bad in (
        dict(coverage=np.zeros(2)),
        dict(observed=1),
        dict(endpoints=z.T),
        dict(timeline=None),
        dict(timeline=t.timeline * float("nan")),
        dict(scores=t.scores + 100),
    ):
        with pytest.raises(ValueError):
            replace(t, **bad).validate()


class Fake:
    motion = SimpleNamespace(identity="f" * 64)
    wheel = SimpleNamespace(identity="a" * 64)
    backend = observer.NumPy

    @staticmethod
    def inspect(history, disparity, plans):
        assert history.actions.shape == (1, 20, 2)
        f, _, x, t, z = example()
        if not disparity.any():
            f.fill(0.0)
        return e.encode(f, plans, x, t, z, bool(disparity.any()))


def test_independence_and_interventions():
    frame = np.ones((1, 4, 8), np.uint16)
    sample = {
        k: np.zeros((1, *v), dtype=corpus.DTYPES.get(k, "<f4"))
        for k, v in corpus.SIZES.items()
    }
    sample.update(disparity=frame, substitute=frame * 3)
    assert d.measured(sample, "masked", 0).sum() == 16
    assert d.measured(sample, "substitute", 0).sum() == 96
    assert d.measured(sample, "blank", 0).sum() == 0
    assert d.measured(sample, "test", 0).sum() == 32
    a = d.observe(Fake(), sample, "test")
    sample["touch"][0, 0, [2, 9]] = True
    sample["path"][:] = 1.2
    b = d.observe(Fake(), sample, "test")
    assert b.event[0, 0] == 2 and np.all(b.event[0, 1:] == 20)
    assert not np.array_equal(a.truth, b.truth)
    for k in ("timeline", "scores", "endpoints", "coverage", "observed"):
        assert np.array_equal(getattr(a, k), getattr(b, k))
    b.event[0, 2] = 21
    with pytest.raises(ValueError):
        b.check(1)
    with pytest.raises(ValueError):
        d.origin("unknown")


def test_cache_verifies_content_support_and_split(tmp_path):
    pytest.importorskip("mujoco")
    raw = tmp_path / "source"
    cache = tmp_path / "cache"
    corpus.build(raw, corpus.recipe(884129, "fit", 1, 1), native=False)
    signature = d.build(raw, cache, "fit", Fake())
    assert d.build(raw, cache, "fit", Fake(), verify=True) == signature
    data, check = d.read(cache, "fit")
    assert check == signature and data.timeline.shape == (1, 7, 20, 2, e.FEATURES)
    meta = cache / "fit" / "manifest.json"
    doc = parse(meta.read_bytes())
    assert d.identity(doc["recipe"])["motion"] == "f" * 64
    with pytest.raises(ValueError):
        d.read(cache, "fit", expected={**doc["recipe"], "part": "dev"})
    doc["files"][0]["sha256"] = "0" * 64
    meta.write_bytes(canonical(doc))
    with pytest.raises(ValueError, match="digest"):
        d.read(cache, "fit")
