import json
from itertools import product

import numpy as np
import pytest

from lease_gaps import NS, analyze, coincidences, compare, explain, paired_timing


def trace(*jobs):
    return np.array(
        [(i, round(a * NS), round(b * NS), 1) for i, (a, b) in enumerate(jobs)],
        dtype=np.int64,
    )


def test_partition_and_first_expiry():
    jobs = trace((0, 4), (40, 42), (64, 80), (102, 102.25))
    res = explain(jobs, 2000)
    assert res["first_rejected_slot"] == 1
    assert res["admitted_before_inhibit"] == 1
    assert res["expired_by_next_dispatch"] == 1
    assert res["expired_during_next_job"] == 1
    assert res["expired_during_delivery"] == 1
    assert res["gaps"] == 3
    for row in res["events"]:
        assert row["elapsed_ns"] == sum(
            row[f + "_ns"]
            for f in ("previous_job", "between_jobs", "current_job", "delay")
        )


def test_late_first_release_and_identical_issue_tick():
    r = explain(trace((149, 149), (169, 169)), 1000)
    assert r["first_rejected_slot"] == r["gaps"] == 0
    r = explain(trace((0, 0.3), (0.5, 0.7)))
    assert r["gaps"] == 0
    assert r["duplicate_issue_ms"] == r["first_rejected_slot"] == 1


def test_delivery_budget_handles_unknown_phase():
    a = trace((0, 0), (39, 39))
    assert explain(a)["guaranteed_gap_budget_ns"] == 0
    assert explain(trace((0, 0), (39, 39.000001)))["guaranteed_gap_budget_ns"] == -1
    for duration in (25.50, 38.99, 39.01, 40.00):
        jobs = trace((0, 0), (duration, duration))
        guarantee = explain(jobs)["guaranteed_gap_budget_ns"]
        # Exhaust all microsecond offsets for these microsecond-aligned jobs.
        phase = np.arange(0, NS, 1000)
        assert ((jobs[-1, 2] + phase + guarantee) // NS).max() == 39
        assert ((jobs[-1, 2] + phase + guarantee + 1000) // NS).max() == 40


def test_same_ten_second_bucket_need_not_be_shared():
    a = trace((0, 0), (40, 40), (60, 60), (80, 80))
    b = trace((0, 0), (20, 20), (40, 40), (81, 81))
    assert paired_timing.compare_intervals(a, b, 3)["both"] == 1
    assert compare({"a": a, "b": b}, 0)["all_writers_intervals"] == 0
    b = trace((0, 0), (42, 42))
    result = compare({"a": a, "b": b}, 0)
    assert result["all_writers_ticks"] == result["all_writers_intervals"] == 1


def test_coincidence_sweep_matches_brute_force():
    rng = np.random.default_rng(17)
    for count, repeats in product(range(1, 5), range(8)):
        events = {}
        expected = {}
        for i in range(count):
            name = str(i)
            events[name] = []
            for _ in range(repeats):
                a, b = sorted(map(int, rng.integers(0, 35, 2)))
                events[name].append(dict(expires_ms=a, arrival_ms=b))
                for tick in range(a, b + 1):
                    expected.setdefault(tick, set()).add(name)
        observed = {}
        prev = None
        for seg in coincidences(events):
            if prev and seg["first_ms"] == prev["last_ms"] + 1:
                assert seg["writers"] != prev["writers"]
            for tick in range(seg["first_ms"], seg["last_ms"] + 1):
                assert tick not in observed
                observed[tick] = set(seg["writers"])
            prev = seg
        assert observed == expected


def test_invalid_receipt(tmp_path):
    (tmp_path / "comparison.json").write_text(json.dumps({"scope": "unrelated"}))
    with pytest.raises(ValueError, match="unknown timing workload"):
        analyze(tmp_path)
