"""Direct marker measurements, coordinate consistency and failure handling."""

from dataclasses import replace
from math import radians

import cv2 as cv
import numpy as np
import pytest

from . import calibrate, fixture as F, measure as M, plane

SEED = calibrate.PILOT


@pytest.fixture(scope="module")
def actual():
    cv.setNumThreads(1)
    return F.surveyed()


@pytest.fixture(scope="module")
def gray(actual):
    return F.pair(SEED, "common", actual)


def test_common_drift_preserves_the_pair_and_table_height(actual):
    drift = F.change(SEED)
    wrong = F.reported(actual, SEED, "common")
    table_xyz = np.array([0.112, -0.06, 0.032])
    changed = np.r_[drift.apply(1000 * table_xyz[:2]) / 1000, table_xyz[2]]
    for good, reported in zip(actual, wrong, strict=True):
        _, _, _, rig = M.geometry(good)
        _, _, _, altered = M.geometry(reported)
        point = rig.rotation @ table_xyz + rig.translation
        assert np.allclose(altered.table_point(point), changed, atol=1e-12)
        assert abs((rig.table_point(point) - altered.table_point(point))[2]) < 1e-12
    assert drift.distance() >= 6


def test_planar_recovery_requires_actual_decoded_marks(actual, gray):
    views, nominal = M.inspect(actual, gray)
    assert nominal.decision == "consistent"
    assert nominal.candidate == M.Change()
    assert nominal.support and len(nominal.support) == 7
    assert all(len(v.marks) == 10 for v in views)
    incorrect = F.reported(actual, SEED, "common")
    _, diagnosis = M.inspect(incorrect, gray)
    assert diagnosis.decision == "review"
    assert 0 < F.localization_mm(SEED, "common", diagnosis.candidate) < 0.65
    assert diagnosis.max_witness_mm < 1.5
    assert set(diagnosis.support).isdisjoint(M.WITNESS)
    assert 0 < diagnosis.scale_mm < 1
    assert np.array_equal(gray[0], F.pair(SEED, "nominal", actual)[0])


def test_independent_marks_do_not_influence_the_estimate(actual, gray):
    views, nominal = M.inspect(actual, gray)

    def shift(view):
        return replace(
            view,
            marks=tuple(
                replace(v, center_mm=(v.center_mm[0] + 7, v.center_mm[1]))
                if v.code in M.WITNESS
                else v
                for v in view.marks
            ),
        )

    altered = tuple(shift(view) for view in views)
    rejected = M.assess(altered)
    assert rejected.decision == "hold" and rejected.candidate is None
    assert rejected.reason == "witness_mismatch"
    assert rejected.estimate == nominal.estimate
    assert M.assess(altered, witnesses=False).candidate == M.Change()


def test_plate_motion_is_detectable_only_if_the_witness_stays_fixed(actual):
    once = F.pair(SEED, "moved_plate", actual)
    views, fit = M.inspect(actual, once)
    assert fit.reason == "witness_mismatch" and fit.candidate is None
    assert M.assess(views, witnesses=False).candidate.distance() > 5
    both = F.pair(SEED, "moved_all", actual)
    _, misled = M.inspect(actual, both)
    assert misled.candidate is not None
    assert misled.candidate.distance() > 5


def test_disagreement_and_partial_evidence_cannot_issue_a_candidate(actual, gray):
    one = F.reported(actual, SEED, "one_eye")
    views, fit = M.inspect(one, gray)
    assert fit.decision == "hold"
    assert M.assess(views, monocular=True).candidate is not None
    _, missing = M.inspect(actual, F.pair(SEED, "missing", actual))
    assert missing.reason == "missing_witness" and missing.candidate is None
    with pytest.raises(ValueError):
        M.assess((views[0], views[0]))
    with pytest.raises(ValueError):
        M.inspect(actual, (gray[0], gray[0]))
    for code in (40, 71):
        duplicate = M.view(actual[0], (*M.decode(gray[0]), (code, np.zeros((4, 2)))))
        assert duplicate.issue == "unexpected_marker"
    bad = np.zeros_like(gray[0])
    assert M.inspect(actual, (bad, gray[1]))[1].decision == "hold"


def test_separation_matches_the_displacement_over_a_disk():
    a, b = M.Change((8.0, -3.0), radians(2)), M.Change((4.0, 5.0), radians(-0.7))
    theta = np.linspace(-np.pi, np.pi, 4096)
    points = np.column_stack((np.cos(theta), np.sin(theta))) * M.DISK_MM
    observed = np.linalg.norm(a.apply(points) - b.apply(points), axis=1)
    assert a.distance(b) == pytest.approx(observed.max(), abs=1e-5)
    assert np.allclose(a.compose(b).apply(points), a.apply(b.apply(points)))
    with pytest.raises(ValueError):
        M.rigid(np.zeros((2, 2)), np.zeros((2, 2)))
    with pytest.raises(ValueError):
        M.Change((np.inf, 0))


def test_calibration_uses_accepted_samples_and_the_upper_order_statistic():
    rows = [[float(i), 2.0] for i in range(1, 25)]
    result = calibrate.quantile(rows)
    assert result == dict(n=24, rank=24, fixed_mm=24.0, multiplier=12.0)
    with pytest.raises(ValueError):
        calibrate.quantile(rows[:18])
    with pytest.raises(ValueError):
        calibrate.quantile([*rows, [np.inf, 2]])
    fit = calibrate.Limits(0.9, 2.0, "pilot")
    checked = M.Evidence("consistent", "small_change", scale_mm=0.5)
    assert fit.strict(checked)
    assert not fit.strict(replace(checked, scale_mm=0.5001))
    assert not fit.strict(M.Evidence("hold", "missing_plate"))
    with pytest.raises(ValueError):
        fit.radius(M.Evidence("consistent", "small_change"))


def test_range_plane_requires_coverage_and_rejects_tilt_but_cannot_see_translation(
    actual,
):
    depth = np.empty((2, 5, 160, 160), np.float32)
    for i, c in enumerate(actual):
        z, _, direction = plane.geometry_grid(c)
        depth[i] = -z / direction
    assert plane.passed(plane.check(actual, depth))
    assert plane.passed(plane.check(F.reported(actual, SEED, "common"), depth))
    assert not plane.passed(plane.check(F.reported(actual, SEED, "tilt"), depth))
    assert not plane.passed(plane.check(actual, depth + np.float32(0.006)))
    depth[1, :, :80, :] = np.nan
    assert plane.check(actual, depth)[1].reason == "insufficient_support"
    depth[1] = np.nan
    assert not plane.passed(plane.check(actual, depth))
    with pytest.raises(ValueError):
        plane.check(actual, depth[:, :4])
    with pytest.raises(ValueError):
        plane.check(actual, -depth)
