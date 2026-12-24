from dataclasses import replace

import numpy as np
import pytest

from .sensor import SHAPE, RIG, Noise, ideal, depth_m, disparity, optics, rays, capture
from .fork import trial_arrays, generate, execute
from .corpus import build, groups, catalog

mj = pytest.importorskip("mujoco")
if mj:
    from rover_dynamics.run import Rig, Motor
    from rover_dynamics.scene import Scene, Patch


def test_plane_box_and_chassis_occlusion():
    r = Rig(Scene(patches=(Patch(1.29, -0.42, 0.1, 0.15, 0.2, 0.7),)))
    z = ideal(r)
    left, right, R = optics(r, Noise())
    np.testing.assert_allclose((right - left) @ R, [0.12, 0, 0], atol=1e-12)
    xyz = left + np.einsum("ij,uvj->uvi", R, rays()) * z[..., None]
    plane = abs(xyz[:, :, 2]) < 1e-6
    box = abs(xyz[:, :, 2] - 0.10) < 1e-5
    assert np.sum(plane) > 6000 and np.sum(box) > 100
    assert np.min(xyz[box, 0]) >= 1.14 - 1e-6
    assert np.max(xyz[box, 1]) <= -0.22 + 1e-6
    assert np.nanmin(z) < 0.32  # chassis is in the camera, never transparent
    assert np.min(xyz[plane, 0]) > 0.7
    assert np.sum(~np.isfinite(z)) > 800
    no_noise = Noise(0, 0, 0)
    units = capture(r, 17, no_noise)
    observed = depth_m(units)
    assert np.array_equal(np.isnan(z), np.isnan(observed))
    np.testing.assert_allclose(observed[box], z[box], atol=0.004)
    assert RIG.camera.fx == 218.0


def test_no_return_disparity_and_frame_integrity():
    z = np.ones(SHAPE, dtype=float)
    z[:10] = np.nan
    a = disparity(z, np.random.default_rng(32), Noise())
    b = disparity(z, np.random.default_rng(32), Noise())
    assert np.array_equal(a, b)
    assert not a[:10].any()
    assert np.isnan(depth_m(a)[:10]).all()
    assert not disparity(z, np.random.default_rng(2), Noise(missing=1, speckle=0)).any()
    with pytest.raises(ValueError):
        depth_m(a.astype(float))
    with pytest.raises(ValueError):
        Noise(missing=1)
    with pytest.raises(ValueError):
        disparity(np.zeros(SHAPE), np.random.default_rng(3), Noise())


def test_counterfactual_requires_equal_prefix_and_reproduces_full_drive():
    trial = generate(554, "ranking", 9)
    base = trial_arrays(trial)
    snap, branches = execute(trial, 1)
    assert len(branches) == 7
    assert base["path"].shape == (3, 7, 20, 3)
    assert np.array_equal(snap.observation, base["disparity"][1])
    assert not np.array_equal(base["disparity"][0], base["disparity"][1])
    assert not np.array_equal(base["disparity"][1], base["disparity"][2])
    r = Rig(trial.variants[1], Motor(**trial.motor))
    # The queue and solver warm start must survive branching.
    for i in (0, 6):
        controls = np.concatenate([trial.past, trial.plans[i]]).repeat(5, axis=0)
        direct = r.run(controls)
        np.testing.assert_array_equal(direct.qpos[100:], branches[i].qpos)
        np.testing.assert_array_equal(direct.normal[100:], branches[i].normal)
    other = replace(trial.variants[2], payload_kg=24)
    with pytest.raises(RuntimeError, match="past"):
        trial_arrays(
            replace(
                trial,
                variants=(trial.scene, trial.variants[1], other),
                plans=trial.plans[:1],
            )
        )


def test_corpus_roundtrip_and_damage(tmp_path):
    args = (tmp_path, 411, "dev", 2)
    fp = build(*args, block=1)
    assert fp == build(*args, block=1) == build(*args, block=1, verify=True)
    assert fp == catalog(tmp_path, "dev")[2]
    assert sum(len(g["past"]) for g in groups(tmp_path, "dev")) == 2
    bad = tmp_path / "dev/group-000000.npz"
    bad.write_bytes(bad.read_bytes() + b"broken")
    with pytest.raises(ValueError, match="checksum"):
        next(groups(tmp_path, "dev"))
    with pytest.raises(ValueError, match="existing"):
        build(*args, block=1)
