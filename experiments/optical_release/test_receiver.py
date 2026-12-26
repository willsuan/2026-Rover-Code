"""Camera observations have no access to release success or controller force."""

from copy import deepcopy
from dataclasses import asdict

import cv2 as cv
import numpy as np
import pytest
from rover_replay.records import canonical, digest, parse

from . import (
    calibrate as C,
    demo,
    detector as D,
    reader as R,
    refine,
    score as S,
    trial as T,
)


@pytest.fixture(scope="module")
def sample():
    # Existing development fixture, outside every receiving-camera split.
    cv.setNumThreads(1)
    b = T.E.Readers.load()
    item = T.T.fixture("matched", 0)
    plan, choice, views = T.approach(item, b)
    readings, observed = T.observe(item, choice, views, T.ALL, True)
    row = dict(
        index=0,
        scene=asdict(item),
        plan=plan,
        receipt=digest(canonical(plan)),
        measurements=readings,
    )
    return row, observed


def test_force_changes_physical_position_without_rewriting_the_original(sample):
    row, observations = sample
    a, b = (row["measurements"][k] for k in T.EXPOSURES)
    assert a["verified"] and b["verified"]
    assert a["jaw"] and b["jaw"] and a["transfer"] == b["transfer"]
    assert np.linalg.norm(b["force_n"]) == pytest.approx(4.0)
    assert a["force_n"] == [0.0] * 3 and a["timestamps"] == b["timestamps"]
    assert np.linalg.norm(np.subtract(a["truth"]["xy_mm"], b["truth"]["xy_mm"])) > 7.0
    assert observations["settled"][0] is observations["pulse"][0]
    assert len(observations["pulse"][1].followup) == 21
    assert C.error(a, "paired") < 1.2 and C.error(b, "paired") < 1.2
    T.vector(parse(canonical(row)), "matched", False)


def test_refuse_to_resume_an_interrupted_transfer(sample):
    row, observations = sample
    for key in T.STOPPED:
        m = row["measurements"][key]
        run, obs, _, _ = observations[key]
        assert m["applied"] and not m["verified"] and not m["truth"]["hit"]
        assert not m["jaw"] and not obs.followup and obs.force_n is None
        assert m["prefix"] == row["measurements"]["settled"]["prefix"]
        with pytest.raises(ValueError, match="verified release"):
            T.I.follow(run, row["scene"]["seed"], False)
    assert row["measurements"]["slip"]["reason"] == "unconfirmed_load"
    assert not row["measurements"]["slip"]["lost"]


def test_single_eye_drift_detectable_but_common_drift_can_pass(sample):
    records = sample[0]["measurements"]
    settled, one, both, missing = (records[k] for k in ("settled", *T.ALTERED))
    assert one["depth"] == settled["depth"] == both["depth"]
    assert one["view"]["status"] == "disagreement"
    assert missing["view"]["estimates"]["paired"] is None
    assert (
        missing["view"]["estimates"]["single"] == settled["view"]["estimates"]["single"]
    )
    assert C.error(both, "paired") > 6.0


def test_reject_reused_depth_or_geometry(sample):
    _, _, eyes, z = sample[1]["settled"]
    other = z.copy()
    other[1, 1] = other[0, 1]
    with pytest.raises(ValueError, match="repeated"):
        D.measure(eyes, other)
    with pytest.raises(ValueError, match="independent"):
        D.measure([eyes[0], eyes[0]], z)
    changed = deepcopy(eyes)
    changed[0]["rotation"][0][0] += 0.01
    with pytest.raises(ValueError, match="nonrigid"):
        D.measure(changed, z)
    other = z.copy()
    other[1, 0, 0, 1] = np.inf
    with pytest.raises(ValueError, match="post-release range"):
        D.measure(eyes, other)
    with pytest.raises(ValueError):
        D.measure(eyes, z.astype(np.float64))
    unavailable = D.measure(eyes, np.full_like(z, np.nan))
    assert unavailable["status"] == "no_signal" and unavailable["scale_mm"] is None


def test_rereading_a_burst_never_conditions_pose_on_marker(sample, tmp_path):
    record = sample[0]["measurements"]["settled"]
    _, obs, eyes, z = sample[1]["settled"]
    demo.capture(tmp_path, "test", eyes, z, obs.timestamps(), record["slides"], False)
    for marker in ([0, 1], [6, 2]):
        value = R.review(tmp_path, marker, uncalibrated=True)
        assert (
            value["view"]["estimates"]["paired"]
            == record["view"]["estimates"]["paired"]
        )
        assert not value["approval"] and value["optical_interval"] == "unavailable"
    path = tmp_path / "capture.json"
    spec = parse(path.read_bytes())
    spec.update(source="recorded", jaw=None)
    path.write_bytes(canonical(spec))
    v = R.review(tmp_path, [0, 0])
    assert v["radius_mm"] is None and v["closed_then_open"] is None
    pixels = tmp_path / "depth.f32"
    raw = pixels.read_bytes()
    pixels.write_bytes(raw[:-1])
    with pytest.raises(ValueError, match="incomplete"):
        R.load(tmp_path)
    pixels.write_bytes(raw[:-1] + bytes([raw[-1] ^ 1]))
    with pytest.raises(ValueError, match="changed"):
        R.load(tmp_path)


def test_no_ambiguous_timing(sample, tmp_path):
    _, obs, eyes, z = sample[1]["settled"]
    demo.capture(tmp_path, "test", eyes, z, obs.timestamps(), None, False)
    _, record, _ = R.load(tmp_path)
    for k, v in (
        ("ms", 0),
        ("error_ms", 3),
        ("seq", 1),
        ("epoch", 2),
        ("sensor_id", "other"),
    ):
        changed = deepcopy(record)
        changed["frames"][1][2][k] = v
        with pytest.raises(ValueError):
            R.timing(changed)
    with pytest.raises(ValueError, match="stale"):
        R.timing(dict(record, now_ms=record["now_ms"] + 81))
    other = deepcopy(record)
    other["frames"][1][2]["ms"] -= 10
    with pytest.raises(ValueError, match="unsynchronized"):
        R.timing(other)


def test_ring_and_jaw_thresholds():
    a = dict(xy_mm=[3, 4])
    assert D.classify(a, [0, 0], 0) == "confirmed"
    assert D.classify(a, [0, 0], 1e-4) == "ambiguous"
    assert D.classify(a, [-1, 0], 0.1) == "outside"
    assert D.classify(None, [0, 0], 0) == "unavailable"
    assert D.classify(a, [0, 0], None) == "unavailable"
    for q in ([np.nan, 1], [13, 0], [1], [0, 1, 2]):
        with pytest.raises(ValueError):
            D.classify(None, q, None)
    slides = np.zeros((5, 2))
    assert D.jaws(True, slides) and not D.jaws(False, slides)
    slides[0, 1] = 0.001
    assert not D.jaws(True, slides)
    slides[0, 1] = np.inf
    with pytest.raises(ValueError):
        D.jaws(True, slides)


def test_aggregate_the_larger_error_and_larger_ratio_separately():
    def observation(x, scale):
        return dict(
            truth=dict(xy_mm=[0, 0]),
            view=dict(estimates=dict(paired=dict(xy_mm=[x, 0])), scale_mm=scale),
        )

    record = dict(measurements=dict(settled=observation(3, 1), pulse=observation(4, 2)))
    assert np.array_equal(C.maxima(record), [4, 3])
    rows = [record] * 19 + [dict(measurements=dict(settled=None, pulse=None))]
    limits = C.limits(rows, "synthetic", False)
    assert (
        limits["available"],
        limits["rank"],
        limits["fixed_mm"],
        limits["multiplier"],
    ) == (19, 19, 4, 3)
    with pytest.raises(ValueError, match="insufficient"):
        C.limits(rows[2:], "synthetic", False)
    assert C.limits(rows[2:], "synthetic", True)["coverage"] is None


def test_only_the_scoring_inputs_may_change_with_endpoint_truth(sample):
    record = sample[0]
    altered = deepcopy(record)
    altered["measurements"]["settled"]["truth"]["hit"] = not record["measurements"][
        "settled"
    ]["truth"]["hit"]
    profile = dict(multiplier=1.0, fixed_mm=1.0)
    assert S.outcome(record, "settled", profile) == S.outcome(
        altered, "settled", profile
    )
    with pytest.raises(ValueError, match="endpoint"):
        T.vector(altered, "matched", False)
    altered = deepcopy(record)
    altered["plan"]["selection"]["error_mm"] += 1.0
    with pytest.raises(ValueError, match="command"):
        T.vector(altered, "matched", False)


def test_hits_and_holds_stay_in_the_denominator():
    counts, _ = S.tabulate(
        ["confirmed", "confirmed", "ambiguous", "withheld"],
        np.array([0, 1, 1, 0], bool),
    )
    assert (
        counts["true"] == counts["false"] == counts["missed"] == counts["withheld"] == 1
    )
    assert sum(counts[k] for k in S.STATES) == 4
    assert set(S.decisions([1, 1], None, None, None, {}).values()) == {"withheld"}


def test_silhouette_linearization():
    # A single measured ray just outside a long edge, away from any joins.
    z = np.array([[10, 18, 0.02, -0.2, -1.0]])
    x = np.array([0.0, 0.0, 0.0, 32.0])
    q = refine.residual(z, x)
    assert len(q) == 1
    e = 1e-5
    jac = np.array(
        [
            (refine.residual(z, x + d)[0, 4] - refine.residual(z, x - d)[0, 4])
            / (2 * e)
            for d in e * np.eye(4)
        ]
    )
    np.testing.assert_allclose(q[0, :4], jac, atol=1e-8)


def test_splits_do_not_recycle_any_receiver_starts():
    for pilot in (True, False):
        seen = set()
        for part, n in T.SIZES.items():
            for i in range(12 if pilot else n):
                item = T.fixture(part, i, pilot)
                assert item.seed not in seen
                seen.add(item.seed)
                assert set(T.cases(part, i, pilot)) <= set(T.ALL)
                if part == "calibration":
                    assert T.cases(part, i, pilot) == T.EXPOSURES
        assert len(seen) == (48 if pilot else 408)


def test_issued_profile_is_pinned_and_separate_from_the_observation(
    sample, tmp_path, monkeypatch
):
    record = sample[0]["measurements"]["settled"]
    _, obs, eyes, z = sample[1]["settled"]
    demo.capture(
        tmp_path, "calibrated", eyes, z, obs.timestamps(), record["slides"], False
    )
    issued = R.issued()
    assert (
        not issued["pilot"]
        and issued["rank"] <= issued["available"] <= issued["starts"]
    )
    value = R.review(tmp_path, [0, 0])
    assert value["profile"] == R.PROFILE
    assert value["radius_mm"] == C.radius(record["view"], issued)
    monkeypatch.setattr(R, "PROFILE", "d" * 64)
    with pytest.raises(ValueError, match="fitted synthetic"):
        R.review(tmp_path, [0, 0])
    assert R.review(tmp_path, [0, 0], uncalibrated=True)["radius_mm"] is None
