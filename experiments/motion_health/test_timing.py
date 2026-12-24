import pytest

from rover_dynamics.recording import import_capture
from rover_replay.records import parse, canonical
from .test_review import Diagnostic, Motion
from .ambiguity import CASES, COUNT, trace, sidecar
from .timing import audit, classify, difference
from .review import Review


def example():
    raw = trace("internal_delay")
    return raw, parse(sidecar(raw, "internal_delay"))


def test_exact_values_cannot_locate_delay_but_device_times_constrain_it():
    raw = trace("reading_delay")
    histories = []
    for label in CASES:
        assert raw == trace(label)
        witness = audit(raw, sidecar(raw, label), source="synthetic")
        summary = witness.interval(0, COUNT)
        w = summary["wheels_phase"]["counts"]
        t = summary["gyro_transport"]["counts"]
        a = summary["left_apply_delay"]["counts"]
        if label == "reading_delay":
            assert w["early"] == t["late"] == a["within"] == COUNT
        if label == "writer_delay":
            assert w["within"] == t["within"] == a["late"] == COUNT
        if label == "internal_delay":
            assert all(v["counts"]["within"] == COUNT for v in summary.values())
        record = import_capture(raw, source="synthetic")
        inspection = Review(Motion(), Diagnostic(), {"temporal": -1}, "fixture")
        result = inspection.inspect(record, clocks=witness)["windows"][0]
        histories.append(result["checks"])
        assert result["history_timing"]["issue_phase"]["counts"]["within"] == 100
    assert histories[0] == histories[1] == histories[2]


def test_absence_ambiguity_and_missing_output_remain_explicit():
    raw, meta = example()
    meta["ticks"][21]["gyro"] = None
    meta["ticks"][152]["left_apply"] = None
    witness = audit(raw, canonical(meta), source="synthetic")
    assert witness.interval(0, 100)["gyro_minus_wheels"]["counts"]["missing"] == 1
    assert witness.interval(0, 100)["left_apply_delay"]["counts"]["missing"] == 0
    assert witness.interval(100, 100)["left_apply_delay"]["first_exception"] == 52
    with pytest.raises(ValueError):
        witness.interval(99, 102)
    assert classify((0, 10), (0, 10)) == "within"
    assert classify((-1, 10), (0, 10)) == "uncertain"
    assert classify((1, 11), (0, 10)) == "uncertain"
    assert classify((11, 12), (0, 10)) == "late"
    assert classify((-10, -1), (0, 10)) == "early"
    assert difference((5, 10), (2, 4)) == (1, 8)
    assert difference((0, 1), None) is None


@pytest.mark.parametrize(
    "change",
    [
        "scope",
        "trace",
        "fields",
        "length",
        "clock",
        "sequence",
        "epoch",
        "receive",
        "issue",
        "event",
    ],
)
def test_disagreement_is_rejected(change):
    raw, m = example()
    tick = m["ticks"][12]
    if change == "scope":
        m["source"] = "bench"
    elif change == "trace":
        raw += b"\n"
    elif change == "fields":
        tick["tick_id"] = 4
    elif change == "length":
        m["ticks"].pop()
    elif change == "clock":
        tick["gyro"][2] = m["ticks"][11]["gyro"][2]
    elif change == "sequence":
        tick["right_apply"][0] += 1
    elif change == "epoch":
        tick["left_apply"][1] = 2
    elif change == "receive":
        tick["wheels"][3] = 0
    elif change == "issue":
        tick["issued_ns"] = 0
    else:
        m["clocks"]["gyro"]["event"] = "receipt"
    with pytest.raises(ValueError):
        audit(raw, canonical(m), source="synthetic")
