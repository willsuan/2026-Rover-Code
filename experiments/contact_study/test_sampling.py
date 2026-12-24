import numpy as np
import pytest

pytest.importorskip("mujoco")

from terrain_forecast.fork import execute, generate, labels, start  # noqa: E402
from .impact import contact_events, review  # noqa: E402
from .replay import Trace, roll, servos  # noqa: E402


def fixture():
    trial = generate(741, "combined", 7)
    rig, snap = start(trial, 1)
    return trial, rig, snap


def test_reference_matches_original_tick_poses_and_contact():
    t, r, s = fixture()
    ref = roll(r, s, t.plans, native=False)
    _, expected = execute(t, 1)
    np.testing.assert_array_equal(ref.qpos, np.stack([a.qpos for a in expected]))
    np.testing.assert_allclose(
        ref.path(), np.stack([labels(a)["path"] for a in expected]), atol=1e-12
    )
    np.testing.assert_array_equal(
        ref.touch(endpoints_only=True), np.stack([a.belly[1:] for a in expected])
    )
    np.testing.assert_allclose(
        ref.tilt(), np.stack([a.tilt for a in expected]), atol=1e-11
    )
    assert ref.force.max() > 100 and ref.touch().any()
    assert review([dict(events=contact_events(r, ref))])["any_contact"] > 0


def test_unsampled_impulse_and_delayed_first_read():
    _, r, _ = fixture()
    f = np.zeros((3, 2, 11))
    f[0, 0, 2] = 50
    f[1, 0, 9] = 24
    f[1, 1, 10] = 10
    f[2, 0, 10] = 1.0
    part = np.where(f > 0, r.model.geom("hull").id, -1)
    data = Trace(np.zeros((3, 3, 17)), f, part)
    events = contact_events(r, data)
    summary = review([dict(events=events)])
    assert events[0]["first_ms"] == 4 and events[0]["sampled_ms"] is None
    assert events[1]["first_ms"] == 18 and events[1]["sampled_ms"] == 40
    assert summary["additional"] == 1 and summary["any_contact"] == 2
    assert summary["delay_max_ms"] == 22 and summary["peak_parts"] == {"hull": 2}


def test_prefix_and_request_guards():
    t, r, s = fixture()
    for invalid in (
        np.full_like(t.plans, np.nan),
        t.plans[:0],
        t.plans[:, :, :1],
        np.full_like(t.plans, 1.4),
    ):
        with pytest.raises(ValueError, match="servo plan"):
            servos(r, invalid)
    with pytest.raises(ValueError):
        roll(r, s, t.plans, native=False, workers=2)
    r.tick(0.0, 0.0)
    with pytest.raises(ValueError, match="snapshot"):
        roll(r, s, t.plans, native=False)


@pytest.mark.parametrize("workers", [1, 3])
def test_native_integration_and_forces_are_exact(workers):
    pytest.importorskip("_contact_sampling")
    trial, rig, snapshot = fixture()
    ref = roll(rig, snapshot, trial.plans, native=False)
    batch = roll(rig, snapshot, trial.plans, workers=workers)
    for key in ("qpos", "force", "part"):
        np.testing.assert_array_equal(getattr(ref, key), getattr(batch, key))


def test_binding_validates_dimensions_and_nonfinite_values():
    lib = pytest.importorskip("_contact_sampling")
    t, r, s = fixture()
    x = servos(r, t.plans)
    with pytest.raises(TypeError):
        lib.simulate(r.model, s.state, x.astype("f4"), 1)
    for state, trial, threads in (
        (s.state, x[:0], 1),
        (s.state[:-1], x, 1),
        (s.state, x, 0),
        (s.state, x, 9),
        (s.state, np.full_like(x, np.inf), 1),
        (s.state, np.full_like(x, 16), 1),
        (np.full_like(s.state, np.nan), x, 1),
    ):
        with pytest.raises(ValueError):
            lib.simulate(r.model, state, trial, threads)
