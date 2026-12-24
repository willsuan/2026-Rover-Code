"""Prefix equivalence, data boundaries and deployment math for passive scores."""

from dataclasses import replace

import numpy as np
import pytest

from . import evidence as e
from . import features as f
from . import model as m
from . import calibrate as cal
from . import recordings as rec


def inputs():
    rng = np.random.default_rng(981321)
    m = rng.normal(size=(8, 36, 3)).cumsum(axis=1) * 0.1
    m[:, 0, 2] = np.pi - 0.03
    m[:, 1, 2] = -np.pi + 0.02
    r = rng.normal(size=(8, 411, 3)).cumsum(axis=1) * 0.07
    c = rng.uniform(-0.95, 0.95, size=(8, 82, 2)).repeat(5, 1)
    return e.observe(m, r, c)


def predictor(kind):
    rng = np.random.default_rng(701)
    s = {
        key: rng.normal(0, 0.1, size=shape).astype("f4")
        for key, shape in m.shape(kind).items()
    }
    s["scale"][:] = 1.0
    return m.Predictor(kind, s)


def test_no_future_requests():
    rng = np.random.default_rng(5)
    z = np.zeros((1, 411, 3))
    u = rng.uniform(-0.95, 0.95, (1, 82, 2)).repeat(5, 1)
    x = e.observe(z[:, :36], z, u)
    assert not x.requests[:, 0].any()
    for j in range(1, 36):
        np.testing.assert_array_equal(x.requests[:, j], u[:, 10 * j - 10 : 10 * j : 5])
    u[:, 350:] = 0
    np.testing.assert_array_equal(e.observe(z[:, :36], z, u).requests, x.requests)


def test_censor_at_exact_receipt_and_classify_once():
    row = dict(
        original={"end_m": 0.251},
        declined=False,
        no_contact_success=False,
        first_hold=None,
        impact={"first_ms": None},
    )
    assert rec.check_label(row)["miss"]
    assert not rec.check_label(dict(row, original={"end_m": 0.25}))["miss"]
    obs = rec.check_label(dict(row, first_hold=33, impact={"first_ms": 600}))
    assert obs["end_ms"] == 600 and not obs["miss"]
    obs2 = rec.check_label(dict(row, first_hold=10, impact={"first_ms": 610}))
    assert obs2["end_ms"] == 200 and not obs2["miss"]
    decline = rec.check_label(dict(row, declined=True, first_hold=0))
    assert not decline["miss"]
    tape = rec.Tape(inputs(), {"end_ms": np.array([600, 200, 0])}, "")
    np.testing.assert_array_equal(tape.active.sum(axis=1), [3, 1, 0])
    z = np.arange(36)[None] + np.zeros((3, 1))
    np.testing.assert_array_equal(cal.alarms(z, 1, tape.active), [400, -1, -1])


def test_pose_and_wheel_reflection():
    x = inputs()
    sign = [1, -1, -1]
    flip = e.Inputs(
        x.measured * sign, x.target * sign, x.requests[:, :, :, ::-1], x.goal * sign
    )
    feat = f.describe(x)
    np.testing.assert_allclose(feat, f.describe(flip), rtol=1e-6, atol=1e-6)
    np.testing.assert_allclose(feat[:, 1, f.NAMES.index("yaw_rate")], 0.25)
    assert not feat[:, 0, f.NAMES.index("slip")].any()
    x.requests[:, 1:3] = 0.95
    np.testing.assert_allclose(
        f.describe(x)[:, 2, f.NAMES.index("saturation_600")], 2 / 3
    )


@pytest.mark.parametrize("kind", m.MODELS)
def test_stream_and_batch_match_for_every_prefix(kind):
    x = inputs()
    model = predictor(kind)
    expected = model(x)
    for t in range(1, 37):
        np.testing.assert_allclose(model(x.until(t)), expected[:, :t], atol=1e-5)
    x.target[:, 15:] = 22
    x.measured[:, 15:] = -14
    x.requests[:, 15:] = 0.9
    np.testing.assert_allclose(model(x)[:, :15], expected[:, :15], atol=1e-5)


def test_observation_contract():
    x = inputs()
    for wrong in (0, 37, False, 2.2):
        with pytest.raises(ValueError):
            x.until(wrong)
    for bad in (
        replace(x, goal=x.goal[:, :2]),
        replace(x, target=x.target[:, :20]),
        replace(x, requests=x.requests[:, :, 0]),
        x.take(slice(0, 0)),
    ):
        with pytest.raises(ValueError):
            f.describe(bad)
    for bad in (0.951, float("nan")):
        x = inputs()
        x.requests[0, -1, 0, 0] = bad
        with pytest.raises(ValueError):
            f.describe(x)
    x = inputs()
    x.requests[2, 0] = 0.01
    with pytest.raises(ValueError):
        f.describe(x)


def test_control_max_and_threshold_ties():
    s = np.zeros((200, 36))
    s[-1, -1] = 50
    s[-2, 3] = 1
    s[5, 35] = 1
    kept = np.ones(len(s), dtype=bool)
    cut = cal.peaks(kept, s)
    assert cut == 1
    when = cal.alarms(s, cut, np.ones_like(s, dtype=bool))
    assert (when[:-1] == -1).all() and when[-1] == 7000
    with pytest.raises(ValueError):
        cal.peaks(kept[:90], s[:90])
    s[4, 30] = np.nan
    with pytest.raises(ValueError):
        cal.alarms(s, cut, np.ones_like(s, dtype=bool))


def test_bad_model_and_split():
    assert list(map(rec.partition, (159, 160, 191, 192))) == [
        "fit",
        "tune",
        "tune",
        "calibration",
    ]
    with pytest.raises(ValueError):
        m.shape("offline")
    net = predictor("linear")
    bad = dict(net.state, scale=np.zeros_like(net.state["scale"]))
    with pytest.raises(ValueError):
        m.Predictor("linear", bad)
    with pytest.raises(ValueError):
        net.scores(np.zeros((2, 37, f.WIDTH)))


@pytest.mark.parametrize("kind", m.MODELS)
def test_saved_math_matches_trainer(kind):
    torch = pytest.importorskip("torch")
    from . import train

    torch.set_num_threads(1)
    torch.manual_seed(88)
    net = train.Warning(kind)
    z = f.describe(inputs())
    mean = np.full(f.WIDTH, 0.1, dtype="f4")
    scale = np.full(f.WIDTH, 0.6, dtype="f4")
    with torch.no_grad():
        baseline = net(train.normalize(z, mean, scale)).numpy()
    raw = train.pack(net, mean, scale)
    impl = m.unpack(raw, kind)
    np.testing.assert_allclose(impl.scores(z), baseline, atol=1e-5)
    with pytest.raises(ValueError):
        m.unpack(raw, "point" if kind != "point" else "temporal")
