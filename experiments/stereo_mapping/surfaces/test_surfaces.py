"""Synthetic checks for nearest-surface order, visibility and evidence isolation."""

import numpy as np
import pytest

from .. import quarry
from ..test_geometry import CAMERA
from . import FEATURES, TEST, compare, fit, reliability, scan


def disk(z=2.0, radius=0.08, normal=(0, 0, -1)):
    return [0, 0, z, 102, 0.8, radius, 0, 3, *normal]


def surface(rows):
    return scan.Surface(
        np.asarray(rows, np.float32),
        np.zeros((len(rows), len(FEATURES)), np.float32),
        None,
    )


def test_oriented_disks_respect_nearest_front_face():
    pytest.importorskip("_surface_checks")
    items = surface([disk(2), disk(1.5), disk(1, normal=(0, 0, 1))])
    result = scan.render(items, np.eye(4), CAMERA)
    assert result.winner[56, 80] == 1 and result.disparity[56, 80] == 16
    assert result.winner[56, 89] == -1 and result.disparity[56, 89] == 0
    n = 1 / np.sqrt(2)
    tilted = scan.render(surface([disk(normal=(n, 0, -n))]), np.eye(4), CAMERA)
    assert tilted.disparity[56, 82] == pytest.approx(11.8)
    assert tilted.disparity[56, 78] == pytest.approx(12.2)
    assert np.array_equal(tilted.support, tilted.image(np.ones(1, bool)))
    with pytest.raises(ValueError, match="disk"):
        scan.render(surface([disk(radius=-1)]), np.eye(4), CAMERA)


def test_intervening_surface_and_free_space_votes_remain_distinct():
    native = pytest.importorskip("_surface_checks")
    cloud = surface([disk()]).points
    d = np.stack([np.full(CAMERA.shape, v, np.float32) for v in (12, 8, 16, 0)])
    w = (d > 0).astype(np.float32)
    gray = np.full(d.shape, 102, np.uint8)
    args = (cloud, scan.transforms([np.eye(4)] * 4), scan.calibration(CAMERA))
    observed = native.evidence(*args, d, w, gray)
    row = dict(zip(FEATURES, observed[0], strict=True))
    assert row["measured"] == 0.75
    for key in ("agreement", "contradiction", "occluded"):
        assert row[key] == pytest.approx(1 / 3)
    assert row["appearance_gap"] == 0 and row["incidence"] == 1
    assert row["vote"] == pytest.approx(np.sqrt(0.8) * 1.5 / 6)
    with pytest.raises(ValueError, match="measurement stack"):
        native.evidence(*args, d, w[:2], gray)


def test_unseen_uses_either_source_eye_and_excludes_sky():
    pytest.importorskip("_surface_checks")
    ref = np.full(CAMERA.shape, 12, np.float32)
    ref[:8] = 0
    d = np.zeros((1, 2, *CAMERA.shape), np.float32)
    reference = scan.Reference(np.eye(4)[None], d)

    def hidden():
        return scan.unseen(ref, reference, np.eye(4), CAMERA)

    np.testing.assert_array_equal(hidden(), ref > 0)
    d[0, 1] = 12
    mask = hidden()
    assert mask[56, :11].all()
    assert not mask[56, 13:-1].any()
    d[0, 0] = 8
    assert hidden()[56, 5]
    d[0, 0] = 12
    assert not hidden()[56, 5]


def test_map_and_ground_truth_are_separate(monkeypatch):
    pytest.importorskip("_surface_checks")
    from ..test_geometry import plane

    monkeypatch.setattr(quarry, "CAMERA", CAMERA)

    def sequence(seed):
        for i in range(4):
            pair = plane(i)
            # Deliberately change every reference value while replaying
            # exactly the same measured pairs and preserving display color.
            pose = np.eye(4)
            pose[0, 3] = seed * i
            d = np.full(CAMERA.shape, seed, np.float32)
            rgb = np.repeat(pair.left[:, :, None], 3, axis=2)
            yield i, i * 200000, pair, quarry.Reference(pose, rgb, d, d)

    monkeypatch.setattr(quarry, "frames", sequence)
    a, labels = scan.reconstruct(12, labels=True, count=4, color=True)
    b, other = scan.reconstruct(99, labels=True, count=4, color=True)
    assert not np.array_equal(labels.disparity, other.disparity)
    np.testing.assert_array_equal(a.features, b.features)
    np.testing.assert_array_equal(a.points, b.points)
    np.testing.assert_array_equal(a.color, b.color)


def test_gate_counts_and_unseen_denominator():
    with pytest.raises(ValueError, match="fitting terrain"):
        fit.examples(TEST[0])
    query = scan.Projection(
        np.array([[0, 1, 2, -1]]), np.array([[12, 12, 12, 0]], np.float32)
    )
    confidence = np.array([0.97, 0.95, 0.05], np.float32)
    masks, prob = compare.gates(
        query,
        dict(raw=confidence[::-1], vote=confidence, nonlinear=confidence),
        "nonlinear",
    )
    assert all(masks[name].sum() == 2 for name in ("raw", "vote", "nonlinear"))
    truth = np.array([[12, 8, 0, 12]], np.float32)
    unseen = np.array([[False, True, False, True]])
    row = compare.counts(query, masks, prob, truth, unseen)
    summary = compare.summarize([row])
    assert summary["unseen"] == 2
    assert summary["methods"]["nonlinear"]["unseen_wrong"] == 0.5
    assert summary["methods"]["raw"]["bad"] == 1
    assert summary["methods"]["selected95"]["coverage"] == 0.5
    assert summary["methods"]["selected95"]["bad"] == 0.5
    with pytest.raises(ValueError, match="sky"):
        compare.counts(query, masks, prob, truth, np.ones_like(unseen))


def test_surface_decision_requires_both_endpoints():
    def site(unknown):
        def method(bad, unseen):
            return dict(bad=bad, unseen_wrong=unseen, coverage=0.6, unseen_accepted=0.1)

        return dict(
            hits=99,
            unseen=10,
            methods=dict(
                raw=method(0.1, 0.06),
                vote=method(0.08, 0.05),
                logistic=method(0.07, 0.04),
                nonlinear=method(0.05, unknown),
            ),
        )

    scores = {k: site(0.03) for k in TEST}
    assert compare.decision(scores, "nonlinear")["prefer_learned"]
    scores[TEST[-1]] = site(0.2)
    assert not compare.decision(scores, "nonlinear")["prefer_learned"]
    with pytest.raises(ValueError, match="incomplete"):
        compare.decision({}, "logistic")


def test_numeric_export_and_selection(monkeypatch):
    monkeypatch.setattr(reliability, "EPOCHS", 2)
    rng = np.random.default_rng(127)
    x = rng.normal(size=(800, len(FEATURES))).astype(np.float32)
    y = (x[:, 0] + x[:, 1] + rng.normal(size=800) > 0).astype(np.float32)
    models, losses = reliability.fit((x[:600], y[:600]), (x[600:], y[600:]))
    assert reliability.selected(losses) == "logistic"
    for kind, model in models.items():
        weights = {k: np.array(a, np.float32) for k, a in model.export().items()}
        other = reliability.Model(kind, weights)
        np.testing.assert_array_equal(model.predict(x), other.predict(x))
        weights["spread"][0] = 0
        with pytest.raises(ValueError, match="parameters"):
            reliability.Model(kind, weights)


def test_illustration_requires_exact_input_cloud(tmp_path):
    import json
    from .. import cloud
    from . import illustrate

    item = surface([disk(), disk(3.0)])
    rgb = np.array([[120, 45, 88], [200, 111, 7]], np.uint8)
    colored = scan.Surface(item.points, item.features, rgb)
    info = dict(
        kind="procedural",
        seed=quarry.DEMO,
        columns=list(cloud.COLUMNS),
        count=2,
        cloud="cloud.bin",
        cloud_rgb="cloud.rgb",
        frames=[{}] * 84,
    )
    (tmp_path / "scene.json").write_text(json.dumps(info))
    (tmp_path / "cloud.bin").write_bytes(item.points.astype("<f4").tobytes())
    (tmp_path / "cloud.rgb").write_bytes(rgb.tobytes())
    checks = illustrate.verify_source(tmp_path, colored)
    assert len(checks["cloud_sha256"]) == len(checks["color_sha256"]) == 64
    (tmp_path / "cloud.rgb").write_bytes(rgb[::-1].tobytes())
    with pytest.raises(ValueError, match="differs"):
        illustrate.verify_source(tmp_path, colored)
    info["kind"] = "research"
    (tmp_path / "scene.json").write_text(json.dumps(info))
    with pytest.raises(ValueError, match="procedural"):
        illustrate.verify_source(tmp_path, colored)


def test_exact_novel_camera_mounts_and_query_alignment():
    poses = np.stack([quarry.track(quarry.DEMO, i / 83) for i in range(48)])
    requested = list(scan.requested(poses))
    assert [q.index for q in requested] == [3, 11, 19, 27, 35, 43]
    for i, q in enumerate(requested):
        offset = 1.12 if i % 2 else -0.92
        nominal = poses[q.index]
        np.testing.assert_allclose(
            q.pose[:3, 3], (nominal @ np.array([offset, -0.14, 0, 1]))[:3]
        )
        np.testing.assert_allclose(q.pose @ q.camera_from_map, poses[0], atol=1e-10)
        look = nominal[:3, :3] @ np.array([-offset, 0, 7.0])
        np.testing.assert_allclose(look / np.linalg.norm(look), q.pose[:3, 2])


def test_native_disk_bounds_match_full_ray_plane_intersection():
    pytest.importorskip("_surface_checks")
    rng = np.random.default_rng(883)
    angle = 0.11
    c, s = np.cos(angle), np.sin(angle)
    pose = np.eye(4)
    pose[:3, :3] = [[c, 0, s], [0, 1, 0], [-s, 0, c]]
    pose[:3, 3] = [-0.08, -0.06, 0.01]
    disks = []
    for _ in range(22):
        direction = np.r_[rng.uniform(-1, 1, size=2), -1.0]
        normal = direction / np.linalg.norm(direction)
        row = disk(rng.uniform(1.3, 3.8), rng.uniform(0.045, 0.19), normal)
        row[:2] = rng.uniform(-0.84, 0.84, size=2)
        disks.append(row)
    actual = scan.render(surface(disks), pose, CAMERA)
    y, x = np.indices(CAMERA.shape)
    rays = np.stack(
        (
            (x - CAMERA.cx_px) / CAMERA.f_px,
            (y - CAMERA.cy_px) / CAMERA.f_px,
            np.ones_like(x),
        ),
        axis=-1,
    )
    expected = np.zeros(CAMERA.shape)
    for row in np.array(disks):
        q = pose[:3, :3] @ row[:3] + pose[:3, 3]
        n = pose[:3, :3] @ row[8:]
        if n @ q >= 0:
            continue
        denom = rays @ n
        z = (n @ q) / denom
        dist = np.linalg.norm(z[:, :, None] * rays - q, axis=-1)
        hit = (dist <= row[5]) & (denom < 0)
        d = CAMERA.f_px * CAMERA.baseline_m / z
        expected[hit] = np.maximum(d[hit], expected[hit])
    np.testing.assert_allclose(actual.disparity, expected, atol=2e-5)
