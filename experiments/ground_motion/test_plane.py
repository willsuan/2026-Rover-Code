"""Independent image checks across drops, motor reversals and gains."""

import numpy as np
import pytest
from visual_motion import scene as S, imu, profile
from . import plane as P, observer as O, generate as G, corpus as C


def flat(angle=0.0):
    c, s = np.cos(angle), np.sin(angle)
    return imu.Interval(np.array([[c, -s, 0], [s, c, 0], [0, 0, 1]]), np.eye(3), angle)


def exposure():
    return np.random.default_rng(39603).integers(
        0, 190, S.MOUNT.calibration.shape, "u1"
    )


def test_identity_and_gain():
    a = exposure()
    view = O.Observer(S.MOUNT, a)
    result, why = view.update(1, np.rint(a * 1.14).astype("u1"), flat())
    assert not why and abs(result[7] - 1.14) < 0.01
    assert np.linalg.norm(result[1:3]) < 0.002
    assert result[8] < 1.0 and (result[13:16] == 0.0).all()


def test_pure_rotation_and_lever_arm():
    # Use a ground scatter in global coordinates. For a stationary body
    # origin, only camera offset and the measured rotation change the rays.
    rig = P.Geometry(S.MOUNT)
    photo = P.image(exposure(), rig.cam)
    B = flat(0.08).previous_from_current
    sample = rig.project(photo, photo, B.T, np.array([0.0, 0.0, 1.0]))
    world = (sample.points @ rig.body.T + rig.offset) @ B.T
    assert np.max(abs(world[:, 2] + rig.config.body_height)) < 1e-10
    raw = rig.project(photo, photo, np.eye(3), np.array([0.0, 0.0, 1.0]))
    assert np.max(abs(raw.points @ rig.body.T + rig.offset - world)) < 1e-10


def test_periodic_grid_and_signs():
    count = len(P.grid())
    assert count == 117
    assert np.array_equal(P.grid()[count // 2], np.zeros(3))
    assert np.allclose(P.grid(), -P.grid()[::-1])
    assert not P.grid().flags.writeable


def test_breaks_continuity_after_missing():
    a = exposure()
    v = O.Observer(S.MOUNT, a)
    a.fill(3)
    x, reason = v.update(1, exposure(), flat())
    assert not reason and not x[1:4].any()
    v.prior[:] = 0.03
    for j, image in enumerate([None, a], 2):
        row, cause = v.update(j, image, flat())
        assert not row.any() and cause == "missing" and not v.prior.any()
    assert v.update(4, a, flat())[1] == "low contrast"


def test_invalid_sensor_ends_stream():
    v = O.Observer(S.MOUNT, exposure())
    with pytest.raises(ValueError):
        v.update(1, exposure().T, flat())
    with pytest.raises(ValueError, match="aborted"):
        v.update(1, exposure(), flat())


@pytest.mark.parametrize("name", G.OTHER)
def test_camera_intervention_keeps_same_plant(name):
    a = G.draw(G.PILOT, "compound", 0)
    b = G.draw(G.PILOT, name, 0)
    assert (a.seed, a.index, a.kind, a.texture, a.errors) == (
        b.seed,
        b.index,
        b.kind,
        b.texture,
        b.errors,
    )
    assert a.optical != b.optical or a.dropped != b.dropped
    assert profile.load()[1].calibration == S.MOUNT.calibration


def test_pair_does_not_allow_enhanced_gyro():
    data = np.zeros((3, 50, 3), "f4")
    v = C.Dataset({"raw": data}, data, {}, ("a", "b", "c"), (), ())
    with pytest.raises(ValueError):
        C.separate(v, v)
    x = C.Dataset({"raw": data + 1}, data, {}, v.identities, (), ())
    with pytest.raises(ValueError):
        C.same(v, x)
