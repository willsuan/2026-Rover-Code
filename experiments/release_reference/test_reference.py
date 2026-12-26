from copy import deepcopy

import cv2 as cv
import numpy as np
import pytest
from rover_replay.records import canonical, parse
from release_render import check

from . import bridge as B, fixture as F, observer as A, trial as T, survey


@pytest.fixture(scope="module")
def episode():
    cv.setNumThreads(1)
    profile = A.Profile.issued()
    row, payload = T.evaluate(
        "matched", 0, T.O.E.Readers.load(), True, profile, collect=F.CASES
    )
    return row, payload, profile


def test_independent_survey_and_referenced_kinematics(episode):
    _, payload, profile = episode
    data = survey.build()
    assert data["fit"]["fit_rows"] == 100
    assert data["fit"]["validation_rows"] == 40
    assert data["fit"]["heldout_p95_m"] < 0.001
    _, _, run, obs, _, _, _, q = payload["nominal"]
    model = B.predict(profile.arm, q)
    np.testing.assert_allclose(model.axes.T @ model.axes, np.eye(2), atol=1e-10)
    snapshot = obs.window[-1][1]
    actual = (
        snapshot.geom_xpos[run.sim.bridge] * 1000
        - B.ORIGIN_MM
        - 6 * snapshot.geom_xmat[run.sim.bridge].reshape(3, 3)[:, 0]
    )
    assert np.linalg.norm(model.center - actual) < 2.0


def test_scalar_boxes_match_the_independent_slab_intersections(episode):
    _, payload, _ = episode
    _, _, run, obs, cameras, _, _, _ = payload["nominal"]
    for camera in cameras:
        result = check.compare(run.sim.model, obs.window[-1][1], camera)
        assert result["pixels"] == 25600 and result["boxes"] > 10000
        assert result["max_m"] < check.TOLERANCE


def test_rectangle_votes_include_visible_sides_and_agree_with_exhaustive_counts():
    rng = np.random.default_rng(53)
    points = rng.uniform(-75, 75, (200, 2))
    mask = rng.random(200) > 0.5
    delta = rng.uniform(-4, 4, (200, 2))
    votes = B.rectangles(points, mask, delta)
    lo = np.minimum(points, points + delta) - B.HALF
    hi = np.maximum(points, points + delta) + B.HALF
    for i, j in rng.integers(len(B.GRID), size=(100, 2)):
        shift = B.GRID[[i, j]]
        expected = (mask & np.all((lo <= shift) & (shift <= hi), axis=1)).sum()
        assert votes[i, j] == expected


def test_stereo_views_have_actual_occlusion_and_shared_depth_bytes(episode):
    row, payload, _ = episode
    _, _, _, _, _, depth, imgs, q = payload["nominal"]
    assert any(x["hidden"] > 0 for x in row["occlusion"]["nominal"])
    assert all(41 not in ids for ids in row["observed"]["nominal"]["review"]["visible"])
    assert all(payload[key][5] is depth for key in F.CASES)
    assert all(
        np.array_equal(a, b) for a, b in zip(payload["both"][6], imgs, strict=True)
    )
    assert payload["both"][7] == q
    assert payload["encoder"][7][0] == q[0] + F.BIAS_RAD


def test_observers_disagree_on_translated_plate_and_cameras(episode):
    row, _, _ = episode

    def answer(key, method):
        return T.answer(row, key, method)

    assert answer("both", "arm_only")["reason"] == "arm_mismatch"
    assert answer("both", "independent")["state"] == "confirmed"
    assert answer("tilt", "checked")["reason"] == "plane"
    assert answer("one", "checked")["reason"] == "inconsistent_plate"
    assert answer("plate", "witness")["reason"] == "witness_mismatch"
    assert answer("missing", "checked")["reason"] == "missing_witness"
    assert answer("missing", "fallback")["state"] == "confirmed"


def test_shared_motion_and_coupled_counterexample(episode):
    row, _, _ = episode
    assert T.answer(row, "shared", "checked")["reason"] == "accepted"
    assert T.answer(row, "shared", "independent")["reason"] == "arm_mismatch"
    assert T.answer(row, "encoder", "independent")["reason"] == "arm_mismatch"
    assert T.answer(row, "coupled", "independent")["reason"] == "accepted"
    assert T.answer(row, "coupled", "independent")["state"] == "outside"
    assert row["measurements"]["raw"]["truth"]["hit"]


def test_decision_inputs_exclude_scoring_labels_and_goal_cannot_move_the_fit(episode):
    row, payload, profile = episode
    _, _, _, _, cameras, depth, images, q = payload["nominal"]
    v = row["observed"]["nominal"]["review"]
    slides = row["measurements"]["raw"]["slides"]
    other = A.Review(cameras, depth, slides, images, q, [10.0, 0.0], profile).result()
    assert other["frames"][0]["pose"] == v["frames"][0]["pose"]
    assert other["frames"][0]["arm"] == v["frames"][0]["arm"]
    assert other["methods"]["fallback"]["frame"] == v["methods"]["fallback"]["frame"]
    assert other["methods"]["fallback"]["state"] == "outside"


def test_missing_information_does_not_pass_an_independent_check(episode):
    row, payload, profile = episode
    _, _, _, _, cameras, depth, _, _ = payload["nominal"]
    slides = row["measurements"]["raw"]["slides"]
    missing = A.Review(cameras, depth, slides, None, None, [0.0, 0.0], profile).result()
    assert missing["methods"]["arm_only"]["reason"] == "arm_unavailable"
    assert missing["methods"]["fallback"]["reason"] == "missing_images"
    assert B.check(cameras, depth, profile.arm, [0.0] * 4)["reason"] == "joint_limit"


def test_ledger_refuses_changed_sensor_interventions_or_reviews(episode):
    row, _, profile = episode
    T.vector(parse(canonical(row)), "matched", True, profile)
    changed = deepcopy(row)
    changed["observed"]["nominal"]["review"]["methods"]["raw"]["state"] = "withheld"
    with pytest.raises(ValueError, match="post-release"):
        T.vector(changed, "matched", True, profile)
    changed = deepcopy(row)
    changed["residual_mm"]["both"][0] = 0.0
    with pytest.raises(ValueError, match="paired measurements"):
        T.vector(changed, "matched", True, profile)


def test_disjoint_starts():
    seeds = {
        T.fixture(k, i, pilot).seed
        for k, n in T.SIZES.items()
        for pilot in (True, False)
        for i in range(12 if pilot else n)
    }
    assert len(seeds) == 396
    assert min(seeds) > T.T.PILOT + 3000


@pytest.fixture
def recording(episode, tmp_path):
    from . import demo

    row, payload, _ = episode
    _, _, _, obs, cameras, z, images, q = payload["both"]
    demo.write(
        tmp_path,
        "review",
        cameras,
        z,
        obs,
        row["measurements"]["raw"]["slides"],
        images,
        q,
        False,
    )
    return tmp_path


def test_archive_replay_and_no_sensor_trust(recording, episode):
    from . import capture

    row = episode[0]
    goal = row["plan"]["marker_mm"]
    report = capture.inspect(recording, goal)
    assert report["approval"] is False
    assert report["review"]["methods"]["independent"] == T.answer(
        row, "both", "independent"
    )
    withheld = capture.inspect(recording, goal, without_joints=True)
    assert withheld["review"]["methods"]["independent"]["reason"] == "arm_unavailable"
    assert withheld["synthetic_arm"] is None


@pytest.mark.parametrize(
    "what",
    [
        "stale",
        "calibration",
        "timing",
        "identity",
        "unreferenced",
        "command",
        "nonfinite",
        "crossed",
    ],
)
def test_refuse_unbound_sensor_evidence(recording, what):
    from . import capture

    path = recording / "references.json"
    value = parse(path.read_bytes())
    if what == "stale":
        value["arm"]["ms"] -= 9
    if what == "calibration":
        value["frames"][1]["calibration_id"] = "unknown"
    if what == "timing":
        value["frames"][0]["image_ms"] -= 7
        value["frames"][1]["error_ms"] = 2
    if what == "identity":
        value["capture_sha256"] = "0" * 64
    if what == "unreferenced":
        value["arm"]["referenced"][0] = False
    if what == "command":
        value["arm"]["provenance"] = "commanded"
    if what == "nonfinite":
        value["arm"]["q_rad"][0] = "infinite"
    if what == "crossed":
        value["frames"].reverse()
    path.write_bytes(canonical(value) + b"\n")
    with pytest.raises(ValueError):
        capture.load(recording)


def test_no_image_arm_check_requires_no_marker_claim(recording):
    from . import capture

    path = recording / "references.json"
    header = parse(path.read_bytes())
    header.update(frames=None, layout_sha256=None, plate_id=None, witness_id=None)
    path.write_bytes(canonical(header) + b"\n")
    result = capture.inspect(recording, [0.0, 0.0])
    assert result["review"]["methods"]["independent"]["reason"] == "missing_images"
    assert result["review"]["methods"]["arm_only"]["reason"] == "arm_mismatch"


def test_recorded_data_has_no_synthetic_confidence(recording):
    from . import capture
    from rover_replay.records import digest

    spec_path = recording / "capture.json"
    path = recording / "references.json"
    header = parse(path.read_bytes())
    spec = dict(parse(spec_path.read_bytes()), source="recorded")
    spec_path.write_bytes(canonical(spec) + b"\n")
    header.update(source="recorded", capture_sha256=digest(spec_path.read_bytes()))
    path.write_bytes(canonical(header) + b"\n")
    result = capture.inspect(recording, [0.0, 0.0])
    assert result["synthetic_arm"] is result["optical"] is result["table"] is None
    assert all(v["state"] != "confirmed" for v in result["review"]["methods"].values())


def test_one_pose_fallback_matches_original_reference_choice(episode):
    from . import portable, bench

    row, payload, profile = episode
    for key in ("nominal", "both", "missing", "shared", "coupled"):
        _, _, _, _, eyes, z, images, q = payload[key]
        r = portable.observe(
            eyes,
            z,
            row["measurements"]["raw"]["slides"],
            images,
            q,
            row["plan"]["marker_mm"],
            profile,
        )
        assert len(r["frames"]) <= 1
        bench.verify(
            r["decision"], r["frames"], row["observed"][key]["review"], "portable"
        )
