"""Cross-check the fixture with independent vertical rays and actual raw frames."""

import numpy as np
import pytest

from rover_replay.records import digest
from terrain_forecast import preview as grid, sensor
from . import blocks, corpus, world

pytest.importorskip("mujoco")


def test_random_streams():
    samples = [world.layout(5981, part, 2) for part in world.PARTS]
    assert len({key for _, _, key in samples}) == len(samples)
    for split in world.PARTS:
        assert world.layout(5981, split, 2) == world.layout(5981, split, 2)
    for args in (
        (1, "unknown", 0),
        (True, "fit", 0),
        (14, "test", -1),
        (0, "dev", 1024),
    ):
        with pytest.raises(ValueError):
            world.layout(*args)
    with pytest.raises(ValueError):
        world.generator(1, world.FRAMES)


def test_target_is_registered_to_the_settled_body_and_includes_hidden_faces():
    import mujoco as mj
    from rover_dynamics.run import planar

    scene = (
        world.Solid("block", 1.28, 0.25, 0.21, 0.19, 0.116, -0.41),
        world.Solid("disc", 1.57, 0.29, 0.24, 0.24, 0.132, 0.3),
        world.Solid("dome", 2.35, -0.39, 0.187, 0.291, 0.158, 1.2),
    )
    rig = world.fixture(scene)
    pose = planar(rig.data.qpos, rig.data.qvel)[0]
    target = world.target(scene, pose)
    geo = np.empty(1, np.int32)
    for i, j in np.ndindex(target.shape):
        u = grid.X_MIN + (j + 0.5) * grid.RES
        v = grid.Y_MIN + (i + 0.5) * grid.RES
        if u < 0.85:
            # Avoid intersecting the rover in the independent label check.
            assert target[i, j] == 0
            continue
        point = complex(u, v) * np.exp(1j * pose[2]) + complex(*pose[:2])
        p = np.array([point.real, point.imag, 1.0])
        length = mj.mj_ray(
            rig.model, rig.data, p, np.array([0.0, 0.0, -1.0]), None, 1, -1, geo
        )
        assert length > 0 and abs(target[i, j] - (1 - length)) < 1e-6, (
            i,
            j,
            target[i, j],
            length,
        )


def test_first_disparity_matches_single_camera_and_each_readout_is_distinct():
    solids, camera, key = world.layout(398, "dev", 2)
    frames, target = world.render(398, "dev", 2)
    first = sensor.capture(world.fixture(solids), key, camera)
    np.testing.assert_array_equal(first, frames[0])
    assert len({digest(x.tobytes()) for x in frames}) == world.FRAMES
    assert target.max() > 0.12
    np.testing.assert_array_equal(world.render(398, "dev", 2)[0], frames)
    assert not world.render(398, "fit", 2)[1].any()


def test_stereo_shards_replay_resume_and_detect_mismatch(tmp_path):
    spec = corpus.recipe(12947, "fit", 3, step=2)
    expected = corpus.build(tmp_path, spec)
    assert expected == corpus.build(tmp_path, spec)
    assert expected == corpus.build(tmp_path, spec, verify=True)
    spec2, parts, code = corpus.catalog(tmp_path, "fit")
    assert code == expected and spec == spec2 and len(parts) == 2
    with pytest.raises(ValueError):
        corpus.build(tmp_path, corpus.recipe(18, "fit", 3, step=2))
    path = tmp_path / "fit" / parts[0]["name"]
    d = blocks.load(path, parts[0], corpus.check)
    assert set(d) == {"frames", "height"}
    d["height"][0, 0, 1] = np.nan
    with pytest.raises(ValueError):
        corpus.check(d, 2)
    path.write_bytes(b"truncated")
    with pytest.raises(ValueError, match="digest"):
        corpus.build(tmp_path, spec)
    with pytest.raises(ValueError, match="different stereo capture"):
        corpus.build(tmp_path, spec, verify=True)
