"""Synthetic trajectories for the paired geometry decision and fit partition."""

from copy import deepcopy

import numpy as np
import pytest

from rover_replay.records import digest
from ..exposure_transfer import capture, faults
from . import metrics, study, tables, timing


def route(n=80, yaw=0.0, scale=1.0):
    first = dict(frame=0, stamp_us=0, accepted=False, reason="initial")
    rows = [first]
    delta = np.eye(4)
    radians = np.deg2rad(yaw)
    delta[:2, 3] = [scale * np.cos(radians), scale * np.sin(radians)]
    for i in range(n):
        rows.append(
            dict(
                frame=i + 1,
                stamp_us=(i + 1) * 100_000,
                accepted=True,
                reason="ok",
                transform=delta.tolist(),
                recovery=0,
                replaced=0,
            )
        )
    return rows


def measure(a, b, scale=1.0):
    gps = np.zeros((len(a), 3))
    gps[:, 0] = np.arange(len(a))
    return metrics.measurements(
        dict(stock=a, test=b), np.eye(3), gps, dict(stock=1.0, test=scale)
    )


def test_prefix_rms_bearing_and_length_on_known_trajectory():
    rows = route(yaw=5, scale=1.02)
    study.validate(rows)
    result = measure(route(), rows)
    window = result["windows"]["10"]
    assert window["possible"] == window["paired"] == 71
    assert window["stock"]["success"] == 71
    assert window["test"]["success"] == 0
    assert window["test"]["paired_m"]["median"] == pytest.approx(0.2)
    assert result["bearing"]["absolute_deg"]["test"]["p95"] == pytest.approx(5)
    assert result["bend"]["absolute_deg"]["test"]["p95"] < 1e-10
    calibrated = measure(route(), rows, 1 / 1.02)
    assert calibrated["windows"]["10"]["test"]["success"] == 71
    err = 2 * np.sin(np.deg2rad(5 / 2)) * np.arange(81)
    prefix = calibrated["prefix"]["test"]
    assert prefix["end_horizontal_m"] == pytest.approx(err[-1])
    assert prefix["rms_horizontal_m"] == pytest.approx(np.sqrt(np.mean(err**2)))
    with pytest.raises(ValueError, match="unexpected scale"):
        measure(route(), rows, np.nan)


def test_missing_interval_truncates_bearing_and_keeps_local_windows_separate():
    stock, test = route(), route()
    test[31].update(accepted=False, reason="no_pair", transform=None)
    result = measure(stock, test)
    assert result["prefix"]["intervals"] == 30
    assert not result["prefix"]["complete"]
    assert result["bearing"]["paired"] == 21
    assert result["windows"]["10"]["paired"] == 61
    assert result["steps"]["test"]["lost"] == 1
    assert result["steps"]["test"]["rejected"] == {"no_pair": 1}
    assert not metrics.criteria({v: result for v in faults.VIEWS})["passed"]
    test[31]["reason"] = "capture_gap"
    with pytest.raises(ValueError, match="misaligned"):
        measure(stock, test)
    with pytest.raises(ValueError, match="transition"):
        study.validate(test)
    test = route()
    test[35]["transform"][0][0] = -1.0
    with pytest.raises(ValueError, match="transformation"):
        study.validate(test)


def test_decision_checks_separate_disturbance_mean_and_every_tail():
    good = measure(route(yaw=10), route(yaw=6))
    views = {v: deepcopy(good) for v in faults.VIEWS}
    assert metrics.criteria(views)["passed"]
    views["asymmetric"] = measure(route(yaw=10), route(yaw=11))
    decision = metrics.criteria(views)
    assert not decision["passed"]
    assert decision["checks"]["bearing_disturbed"]
    assert not decision["checks"]["bearing_tolerance"]
    views["asymmetric"] = deepcopy(good)
    views["glare"]["steps"]["test"]["new_over_1m"] = 1
    views["veil"]["windows"]["25"]["test"]["paired_m"]["p95"] = 0.01001
    views["veil"]["windows"]["10"]["test"]["success"] -= 2
    result = metrics.criteria(views)
    assert not result["checks"]["no_new_metre_errors"]
    assert not result["checks"]["chord_25_p95"]
    assert not result["checks"]["ten_m_success"]
    del views["veil"]
    with pytest.raises(ValueError, match="incomplete"):
        metrics.criteria(views)


def test_new_metre_errors_are_counted_even_if_rare():
    b = route()
    b[75]["transform"][0][3] = 2.01
    result = measure(route(), b)
    test = result["steps"]["test"]
    assert test["new_over_1m"] == test["over_1m"] == test["over_200mm"] == 1
    assert measure(b, b)["steps"]["test"]["new_over_1m"] == 0


def test_table_marks_absent_bearings_and_preserves_disconnections():
    test = route()
    test[3].update(accepted=False, reason="no_pair", transform=None)
    result = measure(route(), test)
    summary = tables.summarize(result, "test", "test")
    assert summary["test_bearing95_deg"] == ""
    assert summary["test_connected10"] == 68
    assert summary["test_success10"] == 68
    assert summary["test_paired_median10_mm"] == 0
    assert summary["test_accepted"] == 79


def test_calibration_uses_only_three_original_development_routes(tmp_path):
    section = {
        str(n): dict.fromkeys(study.MAIN, x)
        for n, x in ((22, 1.0), (8, 0.91), (21, 1.11))
    }
    assert set(study.fit(section).values()) == {1.0}
    with pytest.raises(ValueError, match="development"):
        study.fit({**section, "12": section["8"]})
    source = capture.write(tmp_path / "dev.json", dict(test=True))
    expected = capture.write(
        tmp_path / "dev-report.json",
        dict(
            format="centre-metrics-1",
            split="dev",
            source=source,
            primary=study.PRIMARY,
            section_scales=section,
            scales=study.fit(section),
        ),
    )
    assert study.calibration(tmp_path, expected) == study.fit(section)
    with pytest.raises(ValueError, match="different development"):
        study.calibration(tmp_path, digest(b"wrong"))
    with pytest.raises(ValueError, match="development digest"):
        study.gather(tmp_path, tmp_path, tmp_path, "eval")


def test_timing_and_capture_grid():
    assert len(tuple(study.cases("dev"))) == 6
    assert len(tuple(study.cases("eval"))) == 8
    assert {n for n, v, _ in study.cases("dev") if v != "original"} == {22}
    assert {timing.order(i)[0] for i in range(len(study.MAIN))} == set(study.MAIN)
    repeats = [dict.fromkeys(study.MAIN, value) for value in ([100] * 16, [5] * 16)]
    stats = timing.summarize([dict(ns=repeats)])
    assert stats["rays"][0]["median_ms"] == pytest.approx(1e-4)
    assert stats["rays"][1]["n"] == 16
    with pytest.raises(ValueError, match="duration"):
        timing.summarize([])
