"""Small local fixtures for clock discipline, exposure pairing and scoring."""

from copy import deepcopy
from dataclasses import replace

import numpy as np
import pytest
from rover_replay.records import canonical, digest
from stereo_quality.data import Images
from study_io import opencv

from ..devon import CAMERA
from ..trails import measure, record
from . import capture, faults, reader, score, timing


def texture(offset=0):
    rng = np.random.default_rng(82)
    image = rng.integers(30, 215, size=CAMERA.shape, dtype="u1")
    return Images(CAMERA, np.roll(image, offset, 1), np.roll(image, offset - 12, 1))


@pytest.mark.parametrize("view", faults.VIEWS)
def test_artificial_exposure_is_reproducible_and_does_not_mutate(view):
    pair = texture()
    clone = texture()
    t = faults.PERIOD.get(view, 13) // 2
    first = faults.apply(pair, 22, t, view)
    again = faults.apply(pair, 22, t, view)
    assert first.camera == CAMERA
    for which in ("left", "right"):
        actual = getattr(first, which)
        np.testing.assert_array_equal(actual, getattr(again, which))
        np.testing.assert_array_equal(getattr(pair, which), getattr(clone, which))
        if view == "veil":
            assert 0 < actual.min() <= actual.max() < 255
            assert actual.std() < getattr(pair, which).std() / 2
        if view == "glare":
            assert (actual == 255).mean() > 0.02
    if view == "asymmetric":
        assert abs(first.left.mean() - first.right.mean()) > 80
    if view == "original":
        assert first is pair


def test_explicit_sections_only():
    assert {key[0] for key in capture.tasks("dev")} == {22}
    assert {key[0] for key in capture.tasks("eval")} == {12, 20}
    assert {key[1] for key in capture.tasks("check")} == {"original"}
    for section, view in (
        (8, "asymmetric"),
        (4, "original"),
        (18, "veil"),
        (11, "original"),
        (5, "original"),
        (22, "other"),
    ):
        with pytest.raises(ValueError):
            faults.apply(texture(), section, 0, view)


def test_missing_white_and_malformed_are_distinct():
    opencv.serial()
    stream = reader.Reader("adaptive")
    pair = texture()
    empty = replace(pair, right=np.full_like(pair.right, 255))
    initial, state = stream.update(0, 10000000, pair)
    assert state == "original" and initial.reason == "initial"
    absent, state = stream.update(1, 20000000, None)
    assert state == "absent" and not absent.accepted
    assert stream.update(2, 30000000, pair)[0].reason == "restart"
    white, state = stream.update(3, 40000000, empty)
    assert state == "unusable" and not white.accepted
    restart, _ = stream.update(4, 50000000, pair)
    assert restart.reason == "restart"
    lost, _ = stream.update(5, 10000000000, pair)
    assert lost.reason == "capture_gap" and not lost.accepted
    with pytest.raises(ValueError, match="wrong recorded stereo input"):
        stream.update(
            6, 10020000000, replace(pair, camera=replace(CAMERA, baseline_m=0.1))
        )
    with pytest.raises(ValueError, match="aborted"):
        stream.update(6, 10020000000, pair)


def test_missing_does_not_erase_clock_check():
    stream = reader.Reader("adaptive")
    stream.update(0, 100, None)
    with pytest.raises(ValueError, match="clock"):
        stream.update(1, 90, None)


def test_unaffected_stream_records_identical_to_reduced_reader():
    pytest.importorskip("_stereo_window")
    pytest.importorskip("_stereo_patch")
    opencv.serial()
    frames = [(200 + i, 1_000_000 + i * 100_000, texture(i)) for i in range(4)]
    rows, _ = record.sequence(frames, CAMERA, "reduced")
    raw = capture.run(frames, "raw")
    adaptive = capture.run(frames, "adaptive")
    assert raw.rows == adaptive.rows == rows
    assert raw.states == ["original"] * 4
    assert raw.pixels == adaptive.pixels
    assert all(p.left.flags.writeable and p.right.flags.writeable for _, _, p in frames)
    assert raw.rows[1]["observations"]


def test_digest_and_clock_fail_closed(tmp_path):
    source = dict(camera={"route": {"first": 20, "last": 21, "number": 22}})
    first = dict(
        frame=20,
        stamp_us=1,
        reason="initial",
        accepted=False,
        transform=None,
        recovery=0,
        replaced=0,
    )
    second = dict(first, frame=21, stamp_us=4_000_001, reason="capture_gap")
    info = dict(
        observations=[first, second], states=["original"] * 2, received="b" * 64
    )
    obj = dict(
        identity=source,
        method="raw",
        view="original",
        evidence=info,
        digest=digest(canonical(info)),
    )
    case = (22, "original", "raw")
    out = capture.path(tmp_path, *case)
    key = capture.write(out, obj)
    stamps = [1, 4_000_001]
    assert capture.load(tmp_path, case, source, stamps) == (info, key)
    with pytest.raises(ValueError):
        capture.validate(case, obj, source, [1, 3_000_001])
    second["reason"] = "restart"
    with pytest.raises(ValueError, match="mismatched"):
        capture.validate(case, obj, source, stamps)
    obj["digest"] = digest(canonical(info))
    with pytest.raises(ValueError, match="inconsistent"):
        capture.validate(case, obj, source, stamps)
    with pytest.raises(ValueError, match="changed transfer"):
        capture.write(out, obj, verify=True)


def chain(breaks=(), step=1.0):
    xyz = np.column_stack([step * np.arange(41), np.zeros((41, 2))])
    return measure.Chain(xyz, np.cumsum(np.isin(np.arange(41), breaks)))


def test_lost_window_is_a_failure_even_if_other_windows_are_perfect():
    gps = chain().xyz
    metrics = score.distance_panel(
        gps, dict(raw=chain(), adaptive=chain((17,)), uniform=chain(step=1.02)), 10
    )
    assert metrics["possible"] == 31 and metrics["common"] == 21
    readers = metrics["readers"]
    assert readers["raw"]["success"] == 31
    assert readers["raw"]["no_longer_good"] == 10
    assert readers["adaptive"]["all_possible_fraction"] == 21 / 31
    assert readers["adaptive"]["supported_m"]["max"] == 0
    assert readers["uniform"]["success"] == 0


def test_method_order_reverses_and_includes_setup():
    for index in range(2 * len(reader.METHODS)):
        assert timing.order(index, False) == timing.order(index, True)[::-1]
    run = capture.Run([], [], "", 3, [10, *([1] * 16)])
    assert timing.sample(run)[0] == 14 and run.times[1] == 1


def test_decision_uses_counts_and_preserves_tail_and_individual_checks():
    baseline = dict(
        complete=True, lost_from_raw=0, new_over_1m=0, launch_horizontal_m=0.3
    )
    original = dict(
        readers={m: baseline.copy() for m in reader.METHODS},
        windows={
            d: dict(
                possible=100,
                readers={
                    m: dict(success=90, supported_m=dict(median=0.025, p95=0.074))
                    for m in reader.METHODS
                },
            )
            for d in ("10", "25")
        },
    )
    views = {name: deepcopy(original) for name in faults.VIEWS}
    for v in faults.VIEWS[1:]:
        views[v]["windows"]["10"]["readers"]["adaptive"]["success"] = 94
    assert score.section_gates(views)["passed"]
    for variant in ("new", "decline", "tail", "loss", "gain"):
        actual = deepcopy(views)
        if variant == "new":
            actual["glare"]["readers"]["adaptive"]["new_over_1m"] = 1
        elif variant == "decline":
            actual["veil"]["windows"]["10"]["readers"]["adaptive"]["success"] = 87
        elif variant == "tail":
            actual["original"]["windows"]["25"]["readers"]["adaptive"]["supported_m"][
                "p95"
            ] = 0.09
        elif variant == "loss":
            actual["original"]["readers"]["adaptive"]["lost_from_raw"] = 1
        else:
            for v in faults.VIEWS[1:]:
                actual[v]["windows"]["10"]["readers"]["raw"]["success"] = 94
        assert not score.section_gates(actual)["passed"]


def test_unsealed_split_never_loads_the_survey(tmp_path, monkeypatch):
    def reject(*a, **kw):
        raise ValueError("unsealed")

    def forbidden(*a, **kw):
        pytest.fail("survey opened on an unsealed stream")

    monkeypatch.setattr(capture, "inspect_split", reject)
    monkeypatch.setattr(record, "route", forbidden)
    monkeypatch.setattr(score.timing, "preflight", lambda: None)
    with pytest.raises(ValueError, match="unsealed"):
        score.run(tmp_path, tmp_path, tmp_path, "eval")


def test_grayscale_conditioning_does_not_create_invisible_texture():
    flat = np.full(CAMERA.shape, 255, "u1")
    assert np.ptp(reader.local(flat)) == 0
    pair = texture()
    x = pair.right[144:320]
    dark = replace(pair, right=20 + (pair.right // 8))
    adjusted, state = reader.Conditioner("adaptive").prepare(dark)
    assert state == "local"
    assert adjusted.right[144:320].std() > dark.right[144:320].std()
    assert adjusted.right[144:320].std() < x.std()
    target, state = reader.Conditioner("switch").prepare(dark)
    assert state == "clahe" and target.camera == CAMERA
    matched, _ = reader.Conditioner("local").prepare(dark)
    np.testing.assert_array_equal(matched.left, adjusted.left)
    np.testing.assert_array_equal(matched.right, adjusted.right)


def test_conditioner_is_independent_of_future_and_does_not_change_sensor_bytes():
    # The estimator cannot inspect pristine copies or route/condition labels.
    raw = texture()
    a = faults.apply(raw, 22, 14, "asymmetric")
    b = faults.apply(raw, 22, 6, "glare")
    for mode in reader.METHODS:
        stream = reader.Conditioner(mode)
        first, state = stream.prepare(a)
        stream.prepare(b)
        second, again = stream.prepare(a)
        assert state == again
        np.testing.assert_array_equal(first.left, second.left)
        np.testing.assert_array_equal(first.right, second.right)
    pristine = faults.apply(texture(), 22, 14, "asymmetric")
    np.testing.assert_array_equal(pristine.left, a.left)
    np.testing.assert_array_equal(pristine.right, a.right)


def test_individual_timing_passes_match_exactly():
    pytest.importorskip("_stereo_window")
    pytest.importorskip("_stereo_patch")
    opencv.serial()
    values = [(100 + i, i * 1_000 + 100_000, texture()) for i in range(17)]
    # Explicit gaps keep this small check independent of feature counts.
    frames = [(n, t * 10000, p) for n, t, p in values]
    data = timing.measure(frames, 3)
    assert set(data["outputs"]) == set(reader.METHODS)
    report = timing.summarize([data])
    assert all(len(v) == 2 and v[0]["n"] == v[1]["n"] == 16 for v in report.values())


def test_bright_low_contrast_is_distinct_from_clipped_light_and_imbalance():
    mild = reader.Lens(165, 16, 0)
    clipped = reader.Lens(165, 16, 0.03)
    bright = reader.Lens(220, 45, 0.4)
    assert reader.select(mild, mild) == "detail"
    assert reader.select(clipped, clipped) == "original"
    assert reader.select(mild, bright) == reader.select(bright, mild) == "local"
    pair = texture()
    washed = Images(CAMERA, 160 + pair.left // 8, 160 + pair.right // 8)
    changed, treatment = reader.Conditioner("adaptive").prepare(washed)
    assert treatment == "detail"
    assert changed.left.std() > washed.left.std()


def test_common_clip_cannot_trigger_a_detail_boost():
    pair = texture()
    left = pair.left.copy()
    right = pair.right.copy()
    left[:250] = right[:250] = 255
    received = Images(CAMERA, left, right)
    corrected, treatment = reader.Conditioner("adaptive").prepare(received)
    assert treatment == "original" and corrected is received


def test_public_tables_only_render_aggregate_measurements():
    import csv
    from io import StringIO
    from xml.etree import ElementTree as ET
    from . import report

    incremental = np.eye(4)
    incremental[0, 3] = 1
    observations = [
        dict(
            accepted=i > 0,
            reason="" if i else "initial",
            transform=incremental.tolist() if i else None,
            frame=i,
            stamp_us=i * 100000,
            recovery=0,
            replaced=0,
            refinement=None,
            tracks=48,
            supported=29,
            landmarks=16,
            long=13,
            iterations=3,
        )
        for i in range(41)
    ]
    trials = {
        m: dict(observations=observations, states=["original"] * 41)
        for m in reader.METHODS
    }
    trials["adaptive"] = deepcopy(trials["adaptive"])
    interrupted = trials["adaptive"]["observations"][18]
    interrupted.update(accepted=False, reason="rejected", transform=None)
    summary = score.condition(trials, np.eye(3), chain().xyz)
    assert summary["common_prefix"]["intervals"] == 17
    assert summary["readers"]["adaptive"]["lost_from_raw"] == 1
    assert summary["readers"]["raw"]["complete"]
    assert not summary["readers"]["adaptive"]["complete"]
    summary["private"] = "excluded"
    doc = dict(
        format="radiometry-audit-1",
        sections={
            str(s): dict(views={v: summary for v in faults.VIEWS})
            for s in faults.EVALUATE
        },
    )
    tables = report.tables(doc)
    assert len(tables) == 2
    for name, data in tables.items():
        values = list(csv.reader(StringIO(data.decode("ascii"))))
        assert len(values) == (193 if name == "windows.csv" else 49)
        assert all(len(row) == len(values[0]) for row in values)
        assert b"excluded" not in data and b"stamp_us" not in data
    svg = report.chart(doc)
    assert ET.fromstring(svg).tag.endswith("svg")
    assert b"excluded" not in svg and b"<image" not in svg
    assert b"67.7%" in svg and b"100.0%" in svg
    summary["windows"]["10"]["readers"]["adaptive"]["success"] = 100
    with pytest.raises(ValueError):
        report.chart(doc)


def test_temporal_metadata_and_measurements_are_immutable(tmp_path):
    entry = tmp_path / "record.json"
    original = {"time": 311, "value": 4}
    key = capture.write(entry, original)
    assert (
        capture.write(entry, original)
        == capture.write(entry, original, verify=True)
        == key
    )
    with pytest.raises(ValueError):
        capture.write(entry, dict(original, time=312))


def test_unrelated_distributions_do_not_count_as_discontinuity_checks():
    # Demonstrate the guard against a passing no-gap fixture.
    cases = {}
    for section in faults.CHECK:
        for method in ("raw", "adaptive"):
            cases[section, "original", method] = dict(
                observations=[
                    dict(accepted=False, reason="initial"),
                    dict(accepted=True, reason=""),
                    dict(accepted=True, reason=""),
                ]
            )
    assert not any(x["passed"] for x in score.check_gaps(cases).values())
    for info in cases.values():
        info["observations"][1].update(accepted=False, reason="capture_gap")
    assert all(x["passed"] for x in score.check_gaps(cases).values())
    cases[21, "original", "adaptive"]["observations"][1]["accepted"] = True
    assert not score.check_gaps(cases)["21"]["passed"]
