"""Numerical equivalence includes uncertain masks, ties and hard failures."""

from dataclasses import replace

import cv2 as cv
import numpy as np
import pytest
from optical_release import demo, pose as P, reader as R, trial as O
from pose_runtime import reader as Q, rotation as B
from rover_replay.records import canonical

from . import audit as A, reader, search as S, study


@pytest.fixture(scope="module")
def banks():
    cv.setNumThreads(1)
    return study.build()[0]


@pytest.fixture(scope="module")
def example():
    cv.setNumThreads(1)
    scene = O.T.fixture("matched", 0)
    plan, choice, views = O.approach(scene, O.E.Readers.load())
    run = O.I.launch(scene, choice.release)
    observation = O.I.follow(run, scene.seed, False)
    cameras = views[0]["cameras"]
    z = O.I.expose(run.sim, observation.window, cameras, scene.seed, scene.style)
    slides = O.gripper(run.result["trace"], observation)
    return (cameras, z, slides, plan["marker_mm"], R.issued()), observation.timestamps()


@pytest.mark.parametrize("dy,dx", [(0, 9), (9, 0), (6, 6), (6, -6)])
def test_witnesses_for_arbitrary_headings_and_subpixel_centers(dy, dx):
    scores = np.full((P.BAND, P.BAND), -0.5, np.float32)
    scores[10, 10] = 0.83
    scores[10 + dy, 10 + dx] = 0.71
    bound = S.separated(scores)
    assert bound == pytest.approx(0.71)
    for i in (0, 31, 45, 89):
        pair = A.witness(scores, bound, i)
        points = np.array([v["xy_mm"] for v in pair])
        assert np.linalg.norm(points[0] - points[1]) > 16
        for center in [points[0], points.mean(0), [1.9999, 4.9999]]:
            assert np.linalg.norm(points - center, axis=1).max() >= 8


def test_sixteen_mm_pair_is_not_used_as_a_strict_witness():
    scores = np.zeros((P.BAND, P.BAND), np.float32)
    scores[5, 2] = scores[5, 10] = 1
    assert S.separated(scores) == 0
    with pytest.raises(ValueError, match="missing separated"):
        A.witness(scores, 1.0, 0)


def test_estimated_winner_can_change_and_original_tie_order_wins():
    true = np.full(S.SHAPE, -0.5, np.float32)
    true[[0, 1], 9, 9] = 0.8
    true[1, 18, 9] = 0.7
    true[2, 5, 5] = 0.696
    mean = true.copy()
    mean[1, 9, 9] += 0.01
    mean[2, 5, 5] -= 0.045
    cut = S.restrict(mean, true.__getitem__)
    assert cut.first == 1
    assert cut.keep.sum() == 3 and cut.keep[2]
    assert cut.scores.max(axis=(1, 2)).argmax() == 0
    assert np.isneginf(cut.scores[3:]).all()
    A.check(true, mean, cut, dict(score=0.9, gap=0.1))


def test_exact_cutoff_is_kept_and_unresolved_ties_can_retain_all():
    cube = np.zeros(S.SHAPE, np.float64)
    cube[0, :, :] = 0.75
    cube[1, 1, 2] = 0.75 - S.PAD
    cut = S.restrict(cube, cube.__getitem__)
    assert cut.keep.sum() == 2 and cut.keep[1]
    cube[:] = 0
    cut = S.restrict(cube, cube.__getitem__)
    assert cut.first == 0 and cut.keep.all()


def test_observed_violation_falls_back_and_omitted_violation_fails_audit():
    true = np.zeros(S.SHAPE, np.float32)
    true[1] = 0.8
    mean = true.copy()
    mean[1] = 0.95
    assert S.restrict(mean, true.__getitem__) is None
    mean[1] = true[1]
    cut = S.restrict(mean, true.__getitem__)
    raster = dict(score=0.8, gap=0.0)
    true[4, 1, 2] = 0.15
    with pytest.raises(ValueError, match="bound"):
        A.check(true, mean, cut, raster)
    true[4, 1, 2] = 0
    with pytest.raises(ValueError, match="bound"):
        A.check(true, mean, replace(cut, keep=~cut.keep), raster)


@pytest.mark.parametrize("kind", ["flat", "alternating", "negative", "noise"])
def test_exhaustive_scores_for_high_magnitude_and_ambiguous_grids(banks, kind):
    rng = np.random.default_rng(74091)
    support = np.ones((P.SIDE, P.SIDE), np.float32)
    a = support.copy()
    b = rng.uniform(0.95, 1, a.shape).astype(np.float32)
    if kind == "alternating":
        a[::2, ::2] = -1
        b[1::2, 1::2] = -1
    if kind == "negative":
        a[:290] = -1
        b[:290] *= -1
    if kind == "noise":
        a = rng.uniform(-1, 1, a.shape).astype(np.float32)
        b = rng.uniform(-1, 1, b.shape).astype(np.float32)
    burst = S.Burst(banks["prefix"])
    reference = A.Full()
    for img in (a, b, 0.5 * (a + b)):
        grid = P.Map(img, support, np.empty((0, 5)))
        expected = Q.search(grid, reference)
        actual = Q.search(grid, burst)
        assert expected == actual
    assert burst.cut is not None
    A.compare(reference, burst)
    mean = 0.5 * (reference.rows[0] + reference.rows[1])
    metrics = A.check(
        reference.rows[2], mean, burst.cut, dict(score=actual.score, gap=actual.gap)
    )
    assert metrics["max_error"] <= S.PAD


def test_build_and_pairing_guard(monkeypatch):
    left = np.zeros((P.SIDE, P.SIDE), np.float32)
    right = np.ones_like(left)
    pair = 0.5 * (left + right)
    assert S.eligible((left, right, pair))
    assert not S.eligible((left, right, left))
    assert not S.eligible((left, right, pair.astype(float)))
    assert not S.eligible((left, right * 2, pair * 2))
    monkeypatch.setattr(cv, "__version__", "unmeasured")
    assert not S.eligible((left, right, pair))


def test_unsupported_interpolation_path_remains_exhaustive(example, banks, monkeypatch):
    inputs, _ = example
    monkeypatch.setattr(S, "eligible", lambda signals: False)
    burst = S.Burst(banks["cached"])
    A.equal(A.review(inputs, burst), A.review(inputs, None))
    assert len(burst.rows) == 3 and burst.cut is None
    with pytest.raises(ValueError, match="new search"):
        burst.coarse(burst.signals[0])


def test_unavailable_cache_entries_retain_exact_prefix(example):
    inputs, _ = example
    base = B.Bank.build(cache=False)
    burst = S.Burst(base)
    A.equal(A.review(inputs, burst), A.review(inputs, None))
    assert burst.cut.keep.sum() < len(P.ANGLES)


@pytest.mark.parametrize("condition", ["nominal", *O.ALTERED])
def test_complete_review_and_ambiguity_evidence(example, banks, condition):
    inputs, _ = example
    updated = (*O.altered(*inputs[:2], 3453321, condition), *inputs[2:])
    result, summary, timings = study.compare(updated, banks, 2)
    assert set(timings) == set(study.METHODS)
    assert result["state"] == summary["state"]
    if condition == "missing":
        assert summary["reduction"] is None and summary["state"] == "unavailable"
    else:
        reduced = summary["reduction"]
        assert reduced["scores"] == 90 * 57 * 57 and reduced["different"] > 0
        assert summary["mean"]["changed"] or summary["mean"]["gap_error"] == 0


def test_camera_validation_never_relaxes(example, banks):
    (cameras, z, *_), _ = example
    fake = z.copy()
    fake[0, 3] = fake[0, 1]
    with pytest.raises(ValueError, match="repeated"):
        reader.measure(cameras, fake, banks["cached"])
    with pytest.raises(ValueError, match="independent"):
        reader.measure([cameras[0], cameras[0]], z, banks["cached"])
    with pytest.raises(ValueError):
        reader.measure(cameras, z.astype(float), banks["prefix"])
    with pytest.raises(ValueError):
        reader.measure(cameras, z[:, :, :-1, :], banks["prefix"])
    empty = np.full_like(z, np.nan)
    assert reader.measure(cameras, empty, banks["cached"])["status"] == "no_signal"


def test_sensor_only_review_keeps_uncalibrated_records_uncertain(
    example, tmp_path, banks
):
    (cameras, z, slides, marker, _), times = example
    demo.capture(tmp_path, "demo", cameras, z, times, slides, False)
    expected = R.review(tmp_path, marker)
    actual = reader.review(tmp_path, marker, banks["cached"])
    A.equal(actual, expected)
    trace = A.inspect(tmp_path, marker)
    assert sum(trace["angles"]["kept"]) == trace["reduction"]["kept"]
    _, spec, _ = R.load(tmp_path)
    spec.update(source="recorded", jaw=None)
    path = tmp_path / "capture.json"
    path.write_bytes(canonical(spec))
    for xy in (marker, [0.0, 0.0]):
        recorded = reader.review(tmp_path, xy, banks["prefix"])
        A.equal(recorded["view"], actual["view"])
        assert not recorded["approval"]
        assert (
            recorded["radius_mm"] is None
            and recorded["optical_interval"] == "unavailable"
        )
    spec["frames"][1][1]["ms"] -= 16
    path.write_bytes(canonical(spec))
    with pytest.raises(ValueError):
        reader.review(tmp_path, marker, banks["prefix"])


def test_timing_contrast_and_empty_coverage():
    samples = [
        dict(index=i, times={k: [2 + j, 3 + i] for j, k in enumerate(study.METHODS)})
        for i in range(3)
    ]
    comparison = study.timings(samples)["saved"]["cached_to_pair_cached"]
    assert comparison["cpu_ms"]["negative"] == 3
    assert comparison["wall_ms"]["positive"] == 0
    assert study.timings([]) is None
    assert study.totals([], "nominal")["n"] == 0


def test_same_decision_with_changed_measurement_is_a_failure():
    older = dict(state="ambiguous", gap=0.01)
    with pytest.raises(ValueError, match="different optical"):
        A.equal(older, dict(older, gap=np.nextafter(0.01, 1.0)))
