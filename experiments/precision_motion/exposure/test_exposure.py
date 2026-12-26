"""Camera contract, causality and matched-evaluation checks on tiny synthetic inputs."""

from dataclasses import replace

import numpy as np
import pytest

from keyframe_motion.test_edges import REQUESTS, RATES, UP
from stereo_quality.data import Images
from visual_motion import profile as rig
from .. import online, profile, radius
from . import optics, replay, scenes, score, timing, tracker


def frame():
    cam = rig.load()[1].calibration
    a = np.random.default_rng(843).integers(88, 156, cam.shape, dtype="u1")
    return Images(cam, a, a.copy())


def source():
    pair = frame()
    return scenes.Input(
        UP,
        np.zeros((250, 2)),
        np.zeros((251, 3)),
        tuple(pair if i % 2 == 0 else None for i in range(51)),
    )


@pytest.fixture(scope="module")
def release():
    return profile.load()


def test_schedule_never_reads_odd_slots():
    class Even:
        def __getitem__(self, i):
            assert i % 2 == 0
            return i

    blocks = list(replace(source(), frames=Even()).blocks())
    assert [f for *_, f in blocks] == [None if i % 2 else i for i in range(1, 51)]


def test_optics_preserve_sensor_history_and_bytes():
    x = source()
    stamp = scenes.stamp(x.frames)
    hashes = set()
    for view in scenes.VIEWS:
        sample = scenes.intervene(x, view, 14, 256)
        assert (
            sample.up is x.up
            and sample.rates is x.rates
            and sample.requests is x.requests
        )
        hashes.add(scenes.stamp(sample.frames)["digest"])
        assert scenes.stamp(sample.frames) == scenes.stamp(
            scenes.intervene(x, view, 14, 256).frames
        )
        if view == "veil":
            assert all(
                a.min() > 0 and a.max() < 255
                for f in sample.frames[::2]
                for a in (f.left, f.right)
            )
        if view == "clean":
            assert sample is x
    assert len(hashes) == len(scenes.VIEWS)
    assert scenes.stamp(x.frames) == stamp
    with pytest.raises(ValueError):
        scenes.intervene(x, "unknown", 14, 256)
    with pytest.raises(ValueError):
        scenes.intervene(sample, "clean", 14, 256)


def test_blank_and_missing_are_distinct_matched_intervals():
    x = source()
    blank = scenes.intervene(x, "blank", 14, 256)
    gap = scenes.intervene(x, "gap", 14, 256)
    indices = scenes.stamp(gap.frames)["absent"]
    assert len(indices) == 4 and np.all(np.diff(indices) == 2)
    for i in indices:
        assert optics.inspect(i, blank.frames[i]).state == optics.State.UNUSABLE
        assert optics.inspect(i, gap.frames[i]).state == optics.State.ABSENT
        assert optics.prepare(i, blank.frames[i])[0] is None
    assert optics.inspect(1, None).state == optics.State.BETWEEN


def test_no_clip_needed_and_static_weight():
    clean = frame()
    dirty = frame()
    dirty.left[16:65, 24:80] = 32
    assert optics.prepare(2, clean)[0] is clean
    pair, evidence = optics.prepare(2, dirty)
    assert evidence.suspect and evidence.clipped == 0
    assert pair.left.dtype == np.uint8
    assert pair.left[28:42, 32:59].std() == 0
    assert not np.shares_memory(pair.left, dirty.left)
    with pytest.raises(ValueError):
        optics.inspect(3, dirty)


@pytest.mark.parametrize("issue", ["calibration", "shape", "dtype", "object"])
def test_bad_input_is_never_downgraded_to_absence(release, issue):
    f = frame()
    if issue == "calibration":
        f = replace(f, camera=replace(f.camera, f_px=f.camera.f_px + 1))
    elif issue == "shape":
        f.right.shape = (80, 288)
    elif issue == "dtype":
        f.left.dtype = np.int8
    else:
        f = object()
    reader = tracker.Tracker(release, UP, None, fast=False)
    reader.update(1, REQUESTS, RATES, None)
    with pytest.raises(ValueError):
        reader.update(2, REQUESTS, RATES, f)
    with pytest.raises(ValueError, match="aborted"):
        reader.update(2, REQUESTS, RATES, None)


def test_bad_gyro_closes_stream(release):
    reader = tracker.Tracker(release, UP, None, fast=False)
    v = RATES.copy()
    v[0] = np.nan
    with pytest.raises(ValueError):
        reader.update(1, REQUESTS, v, None)
    with pytest.raises(ValueError, match="aborted"):
        reader.update(1, REQUESTS, RATES, None)


@pytest.mark.parametrize("factor", [0.0, float("nan"), float("inf"), False, -0.5])
def test_invalid_scale(release, factor):
    with pytest.raises(ValueError):
        tracker.Tracker(release, UP, None, fast=False, multiplier=factor)


def test_unchanged_history_matches_the_original_reader(release):
    x = source()
    candidate = tracker.Tracker(release, UP, x.frames[0], fast=False, multiplier=2.0)
    old = online.Tracker(release.reader, UP, x.frames[0], fast=False)
    meter = radius.Stream(release.diagnostic, release.recurrent)
    for i, u, g, p in x.blocks():
        if i in (4, 6):
            p = None
        a = candidate.update(i, u, g, p)
        b, obs, z = old.update(i, u, g, p)
        np.testing.assert_array_equal(a.pose, b.pose)
        assert a.scale_m == meter.update(b, obs, z)
        assert a.radius_m == 2.0 * a.scale_m
        assert len(candidate._anchors) <= 7
        if i == 24:
            break


def test_recycled_pixels_cannot_affect_normalized_anchors(release):
    def run(mutate):
        first = frame()
        t = tracker.Tracker(release, UP, first, fast=False)
        if mutate:
            first.left[:] = 245
            first.right[:] = 16
        pair = frame()
        pair.left[20:65, :70] = 205
        t.update(1, REQUESTS, RATES, None)
        out = t.update(2, REQUESTS, RATES, pair)
        assert out.evidence.suspect
        return out.pose

    np.testing.assert_array_equal(run(False), run(True))


def test_absence_and_unusable_have_same_pose_but_different_reason(release):
    f = frame()
    f.right[:] = 255

    def one(p):
        t = tracker.Tracker(release, UP, p, fast=False)
        t.update(1, REQUESTS, RATES, None)
        return t.update(2, REQUESTS, RATES, p)

    absent, blank = one(None), one(f)
    np.testing.assert_array_equal(absent.pose, blank.pose)
    assert absent.reason == "missing" and blank.reason == "unusable"
    assert not blank.updated and not absent.updated


def test_calibration_uses_worst_per_physical_drive():
    a = np.ones((32, 7, 50))
    d = 0.1 * a
    d[-1, 4, 15] = 0.8
    d[0, 0, 1] = 1.2
    assert score.statistic(d, a) == dict(motions=32, rank=32, value=1.2)
    with pytest.raises(ValueError):
        score.statistic(d, np.zeros_like(a))


def test_one_drive_cannot_be_counted_once_per_view():
    error = np.full((2, 7, 50), 0.06)
    error[1, 2:4, -2:] = 0.081
    c = score.coverage(error, np.full_like(error, 0.080))
    assert c["simultaneous"] == 1 and c["steps"] == 700
    assert c["narrow_miss"] == 4 and c["narrow_miss_drives"] == 1
    assert c["end_narrow_miss"] == 2


def test_bootstrap_keeps_blocks_and_pairing():
    d = np.repeat(np.array([1.0, 3.0, 5.0]), 32)[:, None] * np.ones(
        (1, len(replay.METHODS) - 1)
    )
    c = score.paired(d)
    assert c["keyframe"]["interval95_m"] == [3.0, 3.0]
    assert c["always"]["worse"] == 96
    with pytest.raises(ValueError):
        score.paired(d[:-1])


def test_frozen_decision_is_conjunctive():
    def group():
        return dict(
            damaged=dict(
                candidate_minus={
                    name: dict(mean_m=-0.005, interval95_m=[-0.009, -0.001])
                    for name in replay.METHODS[:-1]
                },
                scores={"adaptive": {"over80": 1}, "stacked": {"over80": 2}},
            ),
            clean=dict(
                scores={
                    k: dict(mean_m=0.02, path_m=0.01) for k in ("stacked", "adaptive")
                }
            ),
        )

    groups = {name: group() for name in scenes.GROUPS}
    assert score.decision(groups)["advance_in_simulation"]
    groups["hard"]["damaged"]["candidate_minus"]["keyframe"]["interval95_m"][1] = 0.0
    assert not score.decision(groups)["advance_in_simulation"]
    groups["hard"] = group()
    groups["ordinary"]["clean"]["scores"]["adaptive"]["path_m"] += 0.0021
    assert not score.decision(groups)["advance_in_simulation"]


def test_timing_order_and_trace_checks():
    assert timing.order(9, True) == timing.order(9, False)[::-1]
    assert {timing.order(i, False)[0] for i in range(len(replay.METHODS))} == set(
        replay.METHODS
    )
    a = np.ones((50, 3))
    assert timing.check(a, a.copy()) == 0.0
    with pytest.raises(ValueError):
        timing.check(a, a + 1e-6)
    with pytest.raises(ValueError):
        timing.check(a, a[:-1])


def test_inspection_distinguishes_masks_and_processed_pixels():
    from . import example

    blank = example.images(scenes.intervene(source(), "blank", 14, 256))
    gap = example.images(scenes.intervene(source(), "gap", 14, 256))
    np.testing.assert_array_equal(blank["usable"], gap["usable"])
    np.testing.assert_array_equal(blank["processed"], gap["processed"])
    assert blank["present"].all() and gap["present"].sum() == 22
    assert np.all(blank["received"][~blank["usable"]] == 255)


def test_standalone_replay_matches_shared_controls(release):
    pytest.importorskip("_ground_alignment")
    from keyframe_motion import profile as key_profile
    from study_io import opencv

    opencv.serial()
    key = key_profile.load().reader
    sample = scenes.intervene(source(), "sweep", 14, 256)
    x = replay.compare(sample, release, key)
    assert (x["state"] == optics.State.DEGRADED).any()
    for i, method in enumerate(replay.METHODS):
        poses, scales, ns = timing.measure(method, sample, release, key, 2.0)
        np.testing.assert_allclose(poses, x["poses"][i], atol=1e-12, rtol=0)
        if method == "adaptive":
            np.testing.assert_allclose(scales, 2 * x["scale"][1])
        if method == "stacked":
            np.testing.assert_allclose(scales, x["scale"][0])
        assert len(ns) == 51 and min(ns) > 0


def test_archive_check_detects_missing_and_changed_blank_records():
    st = optics.State
    n = len(scenes.VIEWS)
    states = np.zeros((1, n, 51), np.int8)
    states[..., ::2] = st.NOMINAL
    states[:, -1, 10:18:2] = st.ABSENT
    states[:, -2, 10:18:2] = st.UNUSABLE
    reasons = np.zeros((1, n, 2, 50), np.int8)
    reasons[..., 1::2] = replay.REASONS.index("updated")
    reasons[:, -1, :, 9:17:2] = replay.REASONS.index("missing")
    reasons[:, -2, 1, 9:17:2] = replay.REASONS.index("unusable")
    data = dict(
        truth=np.zeros((1, 50, 3)),
        poses=np.zeros((1, n, len(replay.METHODS), 50, 3)),
        reason=reasons,
        state=states,
        quality=np.zeros((1, n, 51, 2)),
        closure_m=np.full((1, n, 50), -1.0),
        scale=np.ones((1, n, 2, 50)),
    )
    replay.validate(data, 1)
    data["poses"][0, -2, replay.METHODS.index("sticky"), 1, 0] = 1
    with pytest.raises(ValueError, match="fallback"):
        replay.validate(data, 1)
    data["poses"][0, -2, replay.METHODS.index("sticky"), 1, 0] = 0
    data["poses"][0, -1, -1, 25, 0] = 0.25
    with pytest.raises(ValueError):
        replay.validate(data, 1)
    with pytest.raises(ValueError):
        replay.validate({k: v for k, v in data.items() if k != "quality"}, 1)


def _loop_sample(i, *, gap=False):
    from keyframe_motion import edges

    valid = np.array([not gap, i >= 10])
    e = edges.Edges(
        np.array([i - 2, 0 if i >= 10 else -1], dtype="i4"),
        np.array([[0.01, 0.0], [0.47, 0.0]]) * valid[:, None],
        np.zeros((2, edges.WIDTH)),
        valid,
        valid.copy(),
    )
    obs = edges.Update(i, np.zeros(3), np.zeros(edges.BODY), True, e)
    z = online.empty()
    z.refined[:] = valid
    z.fine[:] = e.delta
    z.fine[valid, 0] += 0.001
    return obs, z


def test_closure_only_rejects_inconsistent_long_edge():
    chain = tracker.Closure()
    for i in range(2, 11, 2):
        obs, z = _loop_sample(i)
        c = chain.check(obs, z, optics.Evidence(optics.State.DEGRADED, 0.30))
        if i < 10:
            assert c is None
    assert c == pytest.approx(0.47 - 5 * 0.011)
    assert c > tracker.MAX_CLOSURE_M
    clean, extra = tracker.omit_long(obs, z)
    assert clean.edges.valid.tolist() == [True, False]
    assert extra.refined.tolist() == [True, False]
    np.testing.assert_array_equal(clean.edges.delta[0], obs.edges.delta[0])
    assert not clean.edges.delta[1].any() and not extra.fine[1].any()
    assert obs.edges.valid.all() and z.refined.all()


@pytest.mark.parametrize("scenario", ["nominal", "gap", "good_direct", "good_coarse"])
def test_closure_preserves_nominal_gaps_and_consistent_alternatives(scenario):
    chain = tracker.Closure()
    for i in range(2, 11, 2):
        obs, z = _loop_sample(i, gap=scenario == "gap" and i == 4)
        if i == 10 and scenario == "good_direct":
            z.fine[1] = [0.055, 0]
        if i == 10 and scenario == "good_coarse":
            obs.edges.delta[1] = [0.055, 0]
        ev = (
            optics.Evidence(optics.State.NOMINAL)
            if scenario == "nominal"
            else optics.Evidence(optics.State.DEGRADED, 0.7)
        )
        c = chain.check(obs, z, ev)
    if scenario in ("nominal", "gap"):
        assert c is None
    else:
        assert c == pytest.approx(0)


def test_coarse_gain_preserves_zeros_and_cannot_mutate_direct_images():
    f = frame()
    f.left[:] = 125
    original = f.right.copy()
    assert optics.search(f, optics.Evidence(optics.State.NOMINAL)) is f
    b = optics.search(f, optics.Evidence(optics.State.DEGRADED, 0.95))
    np.testing.assert_array_equal(f.right, original)
    assert (b.left == 125).all()
    assert b.right.std() > f.right.std()
    assert b.right.dtype == np.uint8
    assert optics.search(None, optics.Evidence(optics.State.UNUSABLE, 1.0)) is None
