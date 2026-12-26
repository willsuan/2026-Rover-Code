from copy import deepcopy

import cv2 as cv
import numpy as np
import pytest
from rover_replay.records import canonical, digest, parse
from table_witness import fixture as base
from witness_layout import fixture as placement

from . import trial as T, tracking as J, fixture as F, score, reader


@pytest.fixture(scope="module")
def episode():
    cv.setNumThreads(1)
    b = T.O.E.Readers.load()
    profile = T.A.Profile.issued()
    centers = T.W.layouts()[0]["relocated"]
    for j in range(12):
        row, payload = T.evaluate("matched", j, b, True, profile, centers, collect=True)
        if payload and T.verdict(row, "nominal", "independent")["reason"] == "accepted":
            return row, payload, profile
    pytest.fail("expected a pilot hold with an eligible stationary window")


def case(episode, key):
    row, _, profile = episode
    r = row["observed"][key]
    return r["feedback"], T.clock(row["measurements"][T.RAW]["timestamps"]), profile.arm


def test_distinct_frozen_starts():
    seeds = {
        T.scene(k, i, pilot).seed
        for k, n in T.SIZES.items()
        for pilot in (True, False)
        for i in range(12 if pilot else n)
    }
    assert len(seeds) == 348 and min(seeds) > T.W.PILOT + 3000


def test_rotating_the_lenses_and_rotating_the_marks_have_equal_projections():
    centers = T.W.layouts()[0]["relocated"]
    marks = placement.locations(77021, "nominal", centers)
    altered = F.rotate_marks(marks, -F.LARGE)
    for camera in base.surveyed():
        moved = base.shift(camera, F.rotation(F.LARGE))
        for k in marks:
            np.testing.assert_allclose(
                base.project(camera, altered[k]),
                base.project(moved, marks[k]),
                rtol=0,
                atol=1e-10,
            )
    assert F.discrepancy("moved", F.rotation(F.LARGE)) < 1e-8
    assert F.discrepancy("coupled", F.rotation(F.LARGE)) > 5


def test_logging_does_not_change_controller_or_release(episode):
    row, payload, _ = episode
    item, choice, _, obs, _, exposures = payload
    run = T.I.launch(item, choice.release)
    read = row["measurements"][T.RAW]
    assert digest(canonical(run.result)) == read["transfer"]
    assert digest(canonical(run.witness)) == read["witness"]
    assert row["projection_max_px"] < 1e-8
    assert exposures["nominal"].depth is exposures["coupled"].depth
    assert exposures["moved"].depth is not exposures["coupled"].depth
    assert len({v["transforms"] for v in row["sources"].values()}) == 1
    packet = case(episode, "nominal")[0]
    assert packet["request"]["through_ms"] == obs.timestamps()[-1]
    assert packet["request"]["from_ms"] < obs.timestamps()[0]


def test_discrepancy_veto_does_not_change_sensed_joints_or_baseline(episode):
    row, _, _ = episode
    expected = row["observed"]["nominal"]["original"]
    for k in ("single", "glitch", "delay40", "request", "no_request"):
        assert row["observed"][k]["original"] == expected
    for k in ("late", "common"):
        assert row["observed"][k]["original"] == row["observed"]["coupled"]["original"]
    assert T.verdict(row, "request", "history")["state"] == "withheld"
    assert T.verdict(row, "nominal", "history") == T.verdict(
        row, "nominal", "independent"
    )
    assert T.verdict(row, "glitch", "history") == T.verdict(row, "nominal", "history")


def test_coupled_fault_and_shared_log_defeat(episode):
    nominal = J.check(*case(episode, "nominal"))[1]
    biased = J.check(*case(episode, "coupled"))[1]
    common = J.check(*case(episode, "common"))[1]
    assert biased["history"]["reason"] == "terminal_discrepancy"
    assert biased["history"]["votes"] == 0
    assert common["history"]["reason"] == nominal["history"]["reason"] == "ok"
    assert common["history"]["terminal_mm"] == pytest.approx(
        nominal["history"]["terminal_mm"]
    )
    assert (
        J.check(*case(episode, "late"))[1]["history"]["reason"]
        == "terminal_discrepancy"
    )


def test_missing_and_failed_feedback_can_never_be_filled_by_a_request(episode):
    for key, reason in (
        ("failed", "failed_feedback"),
        ("missing", "missing_feedback"),
        ("skew", "clock"),
        ("delay120", "timeout"),
    ):
        q, results = J.check(*case(episode, key))
        assert q is None and results["independent"]["reason"] == reason
        assert all(v["state"] == "withheld" for v in J.apply(None, results).values())
    for k in ("single", "no_request"):
        q, d = J.check(*case(episode, k))
        assert q is not None and d["independent"]["reason"] == "ok"
        assert d["history"]["reason"] != "ok"


def test_acquisition_time_is_distinct_from_transport_delay(episode):
    nominal, _, _ = case(episode, "nominal")
    q, d = J.check(*case(episode, "delay40"))
    assert q == nominal["samples"][-1]["q_rad"]
    assert d["immediate"]["reason"] == "timeout" and d["immediate"]["wait_ms"] == 0
    assert d["history"]["reason"] == "ok" and d["history"]["wait_ms"] == 40
    assert J.check(*case(episode, "delay120"))[1]["history"]["wait_ms"] == 80


def test_history_needs_three_observed_votes_and_tolerates_one_prior_outlier(episode):
    record, clock, arm = case(episode, "nominal")
    changed = deepcopy(record)
    for j in range(3):
        changed["samples"][j]["q_rad"][0] += 0.02
        q, flags = J.check(changed, clock, arm)
        assert q == record["samples"][-1]["q_rad"]
        assert flags["terminal"]["reason"] == "ok"
        assert (flags["history"]["reason"] == "ok") == (j < 2)


def test_replayed_ledger_and_audit_of_false_holds(episode):
    row, _, profile = episode
    T.vector(parse(canonical(row)), "matched", True, profile)
    result = score.group([row])
    assert result["conditions"]["request"]["methods"]["history"]["false_holds"] == 1
    changed = deepcopy(row)
    changed["observed"]["common"]["feedback"]["request"]["yaw_rad"] += 0.02
    changed["seal"] = digest(canonical([changed["observed"], changed["sources"]]))
    with pytest.raises(ValueError, match="servo intervention"):
        T.vector(changed, "matched", True, profile)


def test_hold_stays_in_all_denominators():
    profile = T.A.Profile.issued()
    row, _ = T.evaluate(
        "negative",
        0,
        T.O.E.Readers.load(),
        True,
        profile,
        T.W.layouts()[0]["relocated"],
    )
    T.vector(row, "negative", True, profile)
    ledger = score.group([row])
    assert ledger["starts"] == ledger["transfer"]["holds"] == 1
    for c in ledger["conditions"].values():
        for method in c["methods"].values():
            assert method["withheld"] == 1 and not method["accepted"]


@pytest.fixture
def recording(episode, tmp_path):
    from . import demo

    row, payload, _ = episode
    demo.write(tmp_path, row, "coupled", payload, False)
    return tmp_path


def test_capture_replays_with_no_hardware_approval(recording, episode):
    row = episode[0]
    result = reader.review(recording, row["plan"]["marker_mm"])
    assert not result["approval"]
    assert canonical(result["result"]) == canonical(row["observed"]["coupled"])


@pytest.mark.parametrize(
    "key",
    (
        "epoch",
        "duplicate",
        "nonfinite",
        "command",
        "stale",
        "layout",
        "camera",
        "recorded",
        "identity",
    ),
)
def test_bad_telemetry_or_images_never_promote_an_estimate(recording, episode, key):
    path = recording / "tracking.json"
    raw = parse(path.read_bytes())
    samples = raw["feedback"]["samples"]
    if key == "epoch":
        samples[-1]["epoch"] += 1
    elif key == "duplicate":
        samples[-1]["seq"] -= 1
    elif key == "nonfinite":
        samples[-1]["q_rad"][0] = None
    elif key == "command":
        samples[-1]["provenance"] = "held_request"
    elif key == "stale":
        raw["frames"][0]["image_ms"] -= 1
    elif key == "layout":
        raw["layout_sha256"] = "0" * 64
    elif key == "camera":
        raw["frames"].reverse()
    elif key == "recorded":
        raw["source"] = "recorded"
    elif key == "identity":
        raw["capture_sha256"] = "0" * 64
    path.write_bytes(canonical(raw))
    with pytest.raises(ValueError):
        reader.review(recording, episode[0]["plan"]["marker_mm"])


def test_four_checked_captures_support_every_telemetry_replay(tmp_path, episode):
    from . import demo, example

    row, payload, _ = episode
    entries = {k: demo.write(tmp_path / k, row, k, payload, False) for k in F.RENDERED}
    clip = dict(observations=entries, marker_world_mm=row["plan"]["marker_mm"])
    expected = row["observed"]
    checked = example.recheck(tmp_path, clip, expected)
    assert set(checked) == set(F.CASES)
    assert checked["delay120"]["exposure"] == "nominal"
    assert checked["noisy_small"]["exposure"] == "small"
    for name, v in checked.items():
        assert canonical(v["result"]) == canonical(expected[name])
    changed = deepcopy(expected)
    changed["glitch"]["diagnostics"]["history"]["reason"] = "different"
    with pytest.raises(ValueError, match="changed telemetry"):
        example.recheck(tmp_path, clip, changed)
    entries["moved"]["tracking_sha256"] = "0" * 64
    with pytest.raises(ValueError, match="changed replay"):
        example.recheck(tmp_path, clip, expected)


@pytest.mark.parametrize("offset", [-1, 0, 1, 2])
def test_sequence_ids_cannot_duplicate_or_reverse_acquisition_evidence(episode, offset):
    log, timing, arm = case(episode, "nominal")
    packet = deepcopy(log)
    stamps = [timing["now_ms"] - 8 * j for j in reversed(range(5))]
    clock = T.clock(stamps)
    for sample, stamp in zip(packet["samples"], stamps, strict=True):
        sample.update(ms=stamp, arrival_ms=stamp)
    first, second = packet["samples"][:2]
    t = stamps[0] + 4
    for p, stamp in ((first, t), (second, t + offset)):
        p.update(ms=stamp, arrival_ms=stamp, error_ms=1)
        assert J.aligned(p, clock["frames"]) == "ok"
    with pytest.raises(ValueError, match="acquisition order"):
        J.check(packet, clock, arm)


def test_held_interval_encloses_measurement_uncertainty(episode):
    log, clock, arm = case(episode, "nominal")
    packet = deepcopy(log)
    packet["samples"][-1]["error_ms"] = 1
    q, d = J.check(packet, clock, arm)
    assert q == log["samples"][-1]["q_rad"]
    assert d["independent"]["reason"] == "ok"
    assert d["history"]["reason"] == "no_held_request"
    packet["request"]["through_ms"] += 1
    assert J.check(packet, clock, arm)[1]["history"]["reason"] == "ok"


def test_earlier_acquisition_outside_the_hold_cannot_cast_a_vote(episode):
    log, clock, arm = case(episode, "nominal")
    packet = deepcopy(log)
    packet["samples"] = packet["samples"][0:2] + packet["samples"][-1:]
    packet["request"]["from_ms"] = packet["samples"][0]["ms"]
    assert J.check(packet, clock, arm)[1]["history"]["reason"] == "ok"
    packet["samples"][0]["error_ms"] = 1
    assert J.check(packet, clock, arm)[1]["history"]["reason"] == "missing_history"


def test_out_of_range_integer_is_an_invalid_angle(episode):
    log, clock, arm = case(episode, "nominal")
    packet = deepcopy(log)
    packet["request"]["yaw_rad"] = 10**500
    with pytest.raises(ValueError, match="invalid request"):
        J.check(packet, clock, arm)
