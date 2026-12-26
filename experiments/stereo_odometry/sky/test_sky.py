"""Exercise a passive vector observer on controlled geometry, faults and clocks."""

from dataclasses import replace
from datetime import datetime, timezone

import numpy as np
import pytest

from .. import attitude
from . import estimator as e, methods as m, observations as o, study, sun

START = int(datetime(2008, 7, 12, 18, tzinfo=timezone.utc).timestamp() * 1_000_000)


def at(seconds):
    return START + int(seconds * 1_000_000)


def turn(degrees, axis=2):
    x = np.eye(4)
    x[:3, :3] = attitude.exp(np.eye(3)[axis] * np.radians(degrees))
    return x


def reading(t, key, v):
    return attitude.Reading(t, key, tuple(map(float, v)))


def solar(t):
    return reading(t, "sun", sun.DEVON.direction(t))


def fixture(n=18):
    delta = np.eye(4)
    delta[0, 3] = 1
    times = tuple(at(k) for k in range(n + 1))
    return o.Session(
        22,
        "reduced",
        "0" * 64,
        np.eye(3),
        times,
        (delta,) * n,
        tuple(x for t in times[1:] for x in (reading(t, "tilt", e.DOWN), solar(t))),
        n,
        None,
    )


def test_utc_enu_and_equatorial_equinox():
    t = int(datetime(2008, 3, 21, 12, tzinfo=timezone.utc).timestamp() * 1_000_000)
    p = sun.Site(0, 0)
    assert p.direction(t)[2] > 0.997
    assert p.direction(t - 6 * 3600_000000)[0] > 0.99
    assert p.direction(t + 6 * 3600_000000)[0] < -0.99
    np.testing.assert_allclose(p.direction(t), sun.Site(0, 360 - 360).direction(t))
    assert np.linalg.norm(sun.DEVON.direction(t)) == pytest.approx(1.0)
    x = sun.DEVON.direction(START)
    assert x[1] < -0.70 and 0.50 < x[2] < 0.65
    for t2 in (-1, True, 1.5, 4102444800_000000):
        with pytest.raises(ValueError):
            p.direction(t2)
    for coordinates in [(1.0, 181.0), (91.0, 0.0), (float("nan"), 0.0)]:
        with pytest.raises(ValueError):
            sun.Site(*coordinates)


def test_rate_interpolation_uses_the_interior_time():
    t = at(0.25)
    event = reading(t, "sun", turn(-3)[:3, :3] @ sun.DEVON.direction(t))
    obs = e.Filter(START, np.eye(3), sun.DEVON, e.Options())
    value = obs.step(at(1), turn(12), [event])
    np.testing.assert_allclose(value, turn(12), atol=1e-12)
    assert obs.ages() == {"tilt": None, "sun": 750_000}


def test_gravity_alone_cannot_fix_heading():
    rotation = turn(4)[:3, :3]
    obs = e.Filter(START, rotation, sun.DEVON, e.Options())
    t = at(1)
    obs.step(t, np.eye(4), [reading(t, "tilt", e.DOWN)])
    np.testing.assert_allclose(obs.rotation, rotation, atol=1.0e-12)
    obs.step(at(2), np.eye(4), [solar(at(2))])
    assert 3.0 < np.rad2deg(attitude.log(obs.rotation)[2]) < 4.0
    assert not np.any(obs.bias)


def test_prior_roll_does_not_create_z_update():
    obs = e.Filter(START, np.eye(3), sun.DEVON, e.Options())
    t = at(1)
    u = turn(6, 1)[:3, :3] @ e.DOWN
    value = obs.step(t, np.eye(4), [reading(t, "tilt", u)])
    r = attitude.log(value[:3, :3])
    assert r[1] < 0 and abs(r[2]) < 1.0e-12


def test_multi_minute_stability_bias_and_monotone_clock():
    obs = e.Filter(START, np.eye(3), sun.DEVON, e.Options())
    inc = turn(0.025)
    inc[0, 3] = 0.5
    for i in range(1, 201):
        t = at(i * 0.4)
        data = obs.step(t, inc, [solar(t), reading(t, "tilt", e.DOWN)])
        np.testing.assert_array_equal(data[:3, 3], inc[:3, 3])
    assert abs(np.rad2deg(attitude.log(obs.rotation)[2])) < 0.2
    assert -0.06 < np.rad2deg(obs.bias[2]) < -0.04
    assert np.linalg.eigvalsh(obs.covariance).min() > -1.0e-10


def test_delayed_malformed_or_future_events():
    for case in ([solar(at(2))], [solar(at(1)), solar(at(0.2))], [solar(at(0.2))] * 2):
        obs = e.Filter(START, np.eye(3), sun.DEVON, e.Options())
        with pytest.raises(ValueError, match="ordering"):
            obs.step(at(1), np.eye(4), case)
        with pytest.raises(ValueError, match="aborted"):
            obs.step(at(1), np.eye(4), [])
    obs = e.Filter(START, np.eye(3), sun.DEVON, e.Options())
    obs.step(at(1), np.eye(4), [])
    obs.step(at(2), np.eye(4), [solar(at(0.5))])
    assert obs.counts == {"expired_sun": 1}
    with pytest.raises(ValueError, match="gap"):
        obs.step(at(6), np.eye(4), [])


def test_invalid_configuration_and_input():
    for kw in (
        dict(noise_deg=0.0),
        dict(tilt_deg=np.nan),
        dict(fixed=True),
        dict(bias_deg=1.0),
        dict(yaw_only=1),
    ):
        with pytest.raises(ValueError):
            e.Options(**kw)
    for invalid in (np.zeros((4, 4)), np.eye(3), np.eye(4) * np.nan):
        obs = e.Filter(START, np.eye(3), sun.DEVON, e.Options())
        with pytest.raises(ValueError):
            obs.step(at(1), invalid, [])
    with pytest.raises(ValueError):
        e.Filter(START, np.diag([1.0, -1.0, 1.0]), sun.DEVON, e.Options())


def test_events_refused_above_innovation_and_near_zenith():
    obs = e.Filter(START, np.eye(3), sun.DEVON, e.Options())
    v = turn(30)[:3, :3] @ sun.DEVON.direction(at(1))
    obs.step(at(1), np.eye(4), [reading(at(1), "sun", v)])
    obs.step(at(2), np.eye(4), [reading(at(2), "sun", (0, 0, 1))])
    assert obs.counts == {"outlier_sun": 1, "near_zenith": 1}
    np.testing.assert_allclose(obs.rotation, np.eye(3))


def test_fault_ledgers_and_missing_angles():
    ctx = fixture()
    doc = m.run(ctx, "jumps")
    assert doc["edits"] == {"measured_vertical": 2}
    assert doc["forecasts"]["steady"]["counts"]["outlier_sun"] == 2
    late = replace(ctx, events=tuple(e for e in ctx.events if e.source == "sun"))
    assert m.run(late, "bias")["edits"] == {"nominal_vertical": 13}
    x = m.run(ctx, "occluded")
    assert x["received"]["sun"] == 12
    for rec in m.run(ctx, "no_vectors")["forecasts"].values():
        np.testing.assert_allclose(
            rec["path"], np.arange(ctx.intervals + 1)[:, None] * [[1.0, 0.0, 0.0]]
        )
    with pytest.raises(ValueError):
        m.present(ctx, "replace_missing_motion")


def test_prefix_ownership_and_empty_prefix():
    a = fixture(18)
    b = replace(a, events=a.events[:18], stamps=a.stamps[:10], turns=a.turns[:9])
    x, y = [m.run(z, "clean")["forecasts"] for z in (a, b)]
    for key in m.ALL:
        assert x[key]["path"][:10] == y[key]["path"]
    zero = fixture(0)
    px = m.run(zero, "clean")["forecasts"]["steady"]["path"]
    result = study.score(px, np.zeros((1, 3)), np.zeros(1))
    assert result["rms_per_m"] is None and result["bearing_deg"] is None


def test_gate_compares_both_controls_and_requires_coverage():
    rec = {"intervals": 28, "stopped": "capture_gap", "methods": {}}
    for name, d in [("vision", 2.0), ("anchored", 1.0), ("steady", 0.1)]:
        rec["methods"][name] = dict(horizontal_m=dict(rms=d), last=dict(horizontal_m=d))
    assert all(study.decision(rec, "steady").values())
    rec["methods"]["anchored"]["last"]["horizontal_m"] = 0.05
    assert not study.decision(rec, "steady")["anchored_last"]
    rec["stopped"] = "insufficient_tracks"
    assert not study.decision(rec, "steady")["coverage"]


def test_blind_propagation_must_match_every_increment():
    s = fixture()
    tiny = s.turns[0].copy()
    tiny[0, 0] += 1.5e-9
    s = replace(s, turns=(tiny,) * s.intervals)
    paths = m.run(s, "no_vectors")["forecasts"]
    assert study.verify_blind(s, paths) > 1e-7
    paths["yaw"]["path"][3][1] += 1e-12
    with pytest.raises(ValueError, match="unexplained"):
        study.verify_blind(s, paths)
    with pytest.raises(ValueError, match="missing blind"):
        study.verify_blind(s, {})
