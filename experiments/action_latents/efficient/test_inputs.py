"""Parity, refusal and numeric edge cases for shared CPU inputs."""

from dataclasses import replace
import numpy as np
import pytest

from contact_study import evidence
from .. import example, observe, portable
from . import audit, inputs


@pytest.fixture(scope="module")
def backend():
    return pytest.importorskip("_future_inputs")


def test_colors_match_integer_ties_and_row_edges(backend):
    rng = np.random.default_rng(202)
    x = rng.integers(0, 256, (4, 60, 96, 3), dtype="u1")
    # Half means following both an even and an odd integer, also near 255.
    x[0, :2, :4] = [0, 1, 254]
    x[0, 2:4, :4] = [1, 2, 255]
    got = backend.colors(x)
    assert got[0, 0, 0].tolist() == [0, 2, 254]
    assert got.tobytes() == observe.images(x).tobytes()
    for bad in (x[:3], x[:, :-1], x[:, :, :, ::-1], x.astype(float), None):
        with pytest.raises(ValueError):
            backend.colors(bad)


def sample(seed):
    rng = np.random.default_rng(seed)
    g = rng.uniform(-0.25, 0.25, (2, 48, 52)).astype("f")
    g[1] = rng.choice([0, 0.05, 0.15, 0.75, 1], (48, 52))
    origin = np.linspace(-0.4, 3.1, 20)
    prior = rng.uniform(-1.2, 1.2, (7, 20, 3)).astype("f")
    prior[:, :, 0] = origin
    controls = rng.uniform(-0.9, 0.9, (7, 20, 2)).astype("f")
    twist = rng.uniform(-1, 1, (7, 20, 3)).astype("f")
    return g, controls, prior, twist


@pytest.mark.parametrize("seed", [0, 99, 314, 123])
def test_sampling_grid_boundaries_and_full_float_inputs(backend, seed):
    g, commands, prior, twist = sample(seed)
    if not seed:
        g[:] = 0
    result = evidence.encode(g, commands, prior, twist, prior[:, -1], bool(seed))
    observed = inputs.samples(g, commands, prior, twist)
    for x, y in zip(
        observed, (result.timeline, result.scores[:, 0], result.coverage), strict=True
    ):
        assert x.dtype == y.dtype and x.shape == y.shape
        assert x.tobytes() == y.tobytes()


def test_third_largest_and_completely_visible(backend):
    g, cmd, prior, twist = sample(9)
    g[0] = 0.125
    g[1] = 1
    prior[:] = 0
    prior[:, :, 0] = 0.85
    timeline, peaks, visible = inputs.samples(g, cmd, prior, twist)
    assert (peaks == 1.25).all() and (visible == 1).all()
    assert (timeline[:, :, :, 0:42:2] == 1.25).all()
    g[1] = 0.10
    _, peaks, visible = inputs.samples(g, cmd, prior, twist)
    assert not peaks.any() and not visible.any()


def test_malformed_numeric_arrays(backend):
    grid, cmd, prior, velocity = sample(50)
    frames = np.zeros((7, 20, 5), "f")
    frames[:, :, 3] = 1
    args = [grid, inputs.offsets(), frames, cmd, velocity]
    for i, x in enumerate(args):
        v = bytearray(x.nbytes + 1)
        shifted = np.ndarray(x.shape, dtype=x.dtype, buffer=v, offset=1)
        shifted[:] = x
        for bad in (
            shifted,
            x[::-1],
            x[:-1],
            x.astype("d"),
            x.astype(">f4"),
            x * np.nan,
        ):
            with pytest.raises(ValueError):
                backend.evidence(*args[:i], bad, *args[i + 1 :])
    frames[3, 9, 3] = 0.25
    with pytest.raises(ValueError, match="rotation"):
        backend.evidence(*args)
    frames[3, 9, 3] = 1
    grid[1, 0, 0] = 1.01
    with pytest.raises(ValueError, match="grid"):
        backend.evidence(*args)
    with pytest.raises(ValueError):
        inputs.samples(grid, cmd, prior[:2], velocity)


def test_native_input_clock_menu_and_blindness(backend):
    pytest.importorskip("_stereo_preview")
    fast = inputs.load()
    base = portable.Replay.load(native=True)
    for i in example.EXAMPLES:
        x = example.load(i)
        for t in (x, dict(x, disparity=np.zeros_like(x["disparity"]))):
            a, b = [m.inspect(t, portable.STAMP) for m in (base, fast)]
            for key in ("state", "policy", "probability", "search"):
                assert (
                    getattr(a.forecast, key).tobytes()
                    == getattr(b.forecast, key).tobytes()
                )
            if t is not x:
                assert not b.supported.any()
        with pytest.raises(ValueError, match="clock"):
            fast.inspect(x, {**portable.STAMP, "disparity": 10})
        with pytest.raises(ValueError, match="fields"):
            fast.inspect(dict(x, truth=None), portable.STAMP)
        with pytest.raises(ValueError, match="steering"):
            fast.inspect(dict(x, plans=x["plans"][::-1]), portable.STAMP)
        x.pop("encoder")
        assert audit.measure(base.reader, fast.reader, [x])["changed"] == {}


def test_nonpaired_screen_rejected(backend):
    pytest.importorskip("_stereo_preview")
    fast = inputs.Reader.load()
    reader = replace(
        fast, base=replace(fast.base, screen=type("Screen", (), {"name": "ridge"})())
    )
    with pytest.raises(ValueError, match="paired"):
        reader.inspect(**example.load(15))


def test_auditor_detects_a_one_bit_change(backend):
    pytest.importorskip("_stereo_preview")
    reference = inputs.Reader.load()

    class Changed:
        def inspect(self, **kwargs):
            d = reference.inspect(**kwargs)
            d["risk"][3] = np.nextafter(d["risk"][3], 1.0)
            return d

    doc = audit.measure(reference, Changed(), [example.load(0)])
    assert doc["changed"]["risk"]["rows"] == 1 and doc["changed"]["risk"]["max_abs"] > 0
    with pytest.raises(ValueError, match="empty"):
        audit.measure(reference, Changed(), [])
