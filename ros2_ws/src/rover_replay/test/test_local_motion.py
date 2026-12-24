from importlib.resources import files
import numpy as np
import pytest

from rover_replay import local_motion as L


def test_profile_is_pinned_and_read_only():
    raw = files("rover_replay").joinpath("profiles", "local-motion-1.json").read_bytes()
    with pytest.raises(ValueError):
        L._load(raw + b" ")
    fir, reader = L._reader()
    for x in (fir, *reader.values()):
        assert not x.flags.writeable
        with pytest.raises(ValueError):
            x.setflags(write=True)


@pytest.mark.parametrize("layout", L.LOCATIONS)
def test_mirror_and_finite_memory(layout):
    left, right = L.Reader(layout), L.Reader(layout)
    rng = np.random.default_rng(512)
    width = len(L.LOCATIONS[layout]) // 2
    for k in range(L.MAX_BLOCKS):
        u = tuple(rng.uniform(-1, 1, size=2).tolist())
        w = tuple(rng.uniform(-3, 3, size=width * 2).tolist())
        gyro = float(rng.normal())
        a = left.feed(u, w, gyro)
        b = right.feed(u[::-1], w[width:] + w[:width], -gyro)
        np.testing.assert_allclose(
            [a.pose.x, a.pose.y, a.pose.yaw, a.spread],
            [b.pose.x, -b.pose.y, -b.pose.yaw, b.spread],
            atol=1e-6,
        )
    assert tuple(map(len, left._past)) == L.DILATIONS
    with pytest.raises(ValueError):
        left.feed(u, w, gyro)


def test_unknown_flag_hidden_channels_and_invalid_measurements():
    with pytest.raises(ValueError):
        L.Reader("middle")
    r = L.Reader("none")
    for u, w, g in [
        ((1.0, 0.0), (0.0, 0.0), 0.0),
        ((True, 0.0), (), 0.0),
        ((1.3, 0.0), (), 0.0),
        ((0.4, 0.4), (), float("nan")),
    ]:
        with pytest.raises(ValueError):
            r.feed(u, w, g)
    assert r.feed((0.6, 0.7), (), 0.4) == L.Reader("none").feed((0.6, 0.7), (), 0.4)
    with pytest.raises(ValueError):
        L.Reader("six").feed((0.0, 0.0), (0.0, 0.0), 0.0)


def test_baseline_disagreement():
    rates = (1.0, 1.0, 1.0, 1.0, 1.0, -1.0)
    result = [
        L.Reader("six", name).feed((0.0, 0.0), rates, 0.0)
        for name in ("average", "median")
    ]
    assert result[0].forward == pytest.approx(4 * L.RADIUS_M / 6)
    assert result[1].forward == pytest.approx(L.RADIUS_M)
    assert all(r.lateral == 0 and r.spread is None for r in result)
