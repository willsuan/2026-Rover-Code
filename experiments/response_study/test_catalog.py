import numpy as np
import pytest

from . import drives, catalog


def test_interventions_change_only_motor_response_and_grip():
    for i in range(50):
        a, b, c, d = [drives.specimen(88123, k, i) for k in drives.PAIRED]
        assert a[0] == b[0] and c[0] == d[0]
        assert a[1] == c[1] and b[1] == d[1]
        assert a[1]["gain"] == b[1]["gain"]
        assert a[0].grip > c[0].grip
        assert min(d[1]["delay"]) > max(a[1]["delay"])
        assert min(b[1]["response_s"]) > max(c[1]["response_s"])
        assert not a[0].patches
        assert a[2].shape == (70, 2)
        assert all(np.array_equal(a[2], x[2]) for x in (b, c, d))
        assert not np.array_equal(a[2], drives.specimen(88123, "dev", i)[2])
        assert not a[2][-10:].any() and np.max(abs(a[2])) <= 0.950001


def test_reject_bad_indices_and_reference_values():
    with pytest.raises(ValueError):
        drives.specimen(17, "invalid", 1)
    with pytest.raises(ValueError):
        drives.specimen(17, "fit", -1)
    a = {k: np.zeros((2, *v), "f4") for k, v in catalog.SHAPES.items()}
    catalog.check(a, 2)
    a["request"][0, -1, 0] = 0.01
    with pytest.raises(ValueError):
        catalog.check(a, 2)


def test_replay_and_alignment(tmp_path):
    pytest.importorskip("mujoco")
    from rover_dynamics.run import Motor, Rig
    from rover_dynamics.observations import relative

    spec = catalog.recipe(88123, "dev", 2, 1)
    key = catalog.build(tmp_path, spec)
    d = catalog.read(tmp_path, "dev")
    assert key == d.manifest
    assert (
        catalog.build(tmp_path, spec)
        == catalog.build(tmp_path, spec, verify=True)
        == key
    )
    floor, motor, actions = drives.specimen(88123, "dev", 1)
    actual = Rig(floor, Motor(**motor)).run(actions.repeat(5, axis=0))
    np.testing.assert_array_equal(
        d.query.history.encoder[1], actual.rates[105:201:5].astype("f4")
    )
    np.testing.assert_array_equal(d.query.history.actions[1], actions[20:40])
    np.testing.assert_array_equal(d.query.plan[1], actions[40:])
    path = relative(actual.pose[None, 205::5], actual.pose[None, 200])
    np.testing.assert_array_equal(d.target.path[1], path[0].astype("f4"))
    f = tmp_path / "dev" / "group-000000.npz"
    f.write_bytes(f.read_bytes()[:-16])
    with pytest.raises(ValueError, match="identity"):
        catalog.read(tmp_path, "dev")
