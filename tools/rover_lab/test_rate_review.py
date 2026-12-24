import copy
from dataclasses import asdict
import pytest

from rover_replay import rate_stream as R
from rover_replay.records import canonical
import rate_review as A
import rate_reference as B


@pytest.fixture
def capture():
    profile = R.Launch("demo", "wheels", "mount", "four", 1, 300)
    data = []
    for i in range(111):
        t = R.Stamp(1, profile.first_ms + 20 * i)
        active = i > R.ZERO
        packet = R.Reading(
            profile.key,
            R.LOCATIONS["four"],
            i,
            t,
            t.ms + 2,
            True,
            not active,
            (0.5, 0.5) if active else (0.0, 0.0),
            (0.01, 0.01, 0.01, 0.01) if not active else (2.0, 2.0, -2.0, -2.0),
            0.002,
        )
        data.append(asdict(packet))
    doc = dict(
        format=A.FORMAT,
        axes=A.AXES,
        units=A.UNITS,
        origin="synthetic",
        blocks=2,
        launch=asdict(profile),
        readings=data,
    )
    poses = [
        dict(taken_ms=data[i]["taken"]["ms"], x_m=0.1, y_m=0.0, yaw_rad=0.0, valid=True)
        for i in (105, 110)
    ]
    ref = dict(
        format="initial-body-poses-1",
        key=profile.key,
        origin="synthetic",
        source="different",
        independent=True,
        readings=poses,
    )
    return doc, ref


def prepared(capture):
    doc, ref = capture
    blob = canonical(doc)
    v = A.review(blob)
    return blob, ref, v


def test_source_resolution(capture, tmp_path):
    blob, ref, v = prepared(capture)
    assert v["origin"] == "synthetic"
    assert len(v["blocks"]) == 2
    assert v["first_direction_conflict_ms"] == 2400
    z = v["blocks"][0]
    assert z["rates_radps"] == pytest.approx([1.791, 1.791, -1.809, -1.809])
    saved = tmp_path / "drift.json"
    A.save(saved, v, False)
    A.save(saved, v, True)
    scored = B.score(blob, A.read(saved), canonical(ref))
    assert scored["methods"]["average"]["first_above_80mm_ms"] == 2400
    with pytest.raises(ValueError):
        B.score(blob, A.read(saved) + b" ", canonical(ref))
    with pytest.raises(ValueError):
        A.save(saved, dict(v, origin="recorded"), True)


@pytest.mark.parametrize(
    "bad",
    [
        "short",
        "extra",
        "stale",
        "missing",
        "order",
        "strings",
        "shape",
        "range",
        "late",
        "clock",
        "key",
        "independence",
        "units",
        "stray",
        "origin",
        "metadata",
    ],
)
def test_malformed_capture_is_refused(capture, bad):
    doc, _ = copy.deepcopy(capture)
    x = doc["readings"][106]
    if bad == "short":
        doc["readings"].pop()
    elif bad == "extra":
        doc["readings"].append(x)
    elif bad == "stale":
        x["received_ms"] += 20
    elif bad == "missing":
        x["healthy"] = False
    elif bad == "order":
        x["channels"] = x["channels"][::-1]
    elif bad == "strings":
        x["rates"] = "0000"
    elif bad == "shape":
        x["rates"] = (0.4, 0.4)
    elif bad == "range":
        x["rates"] = (90.0, 0.0, 0.0, 0.0)
    elif bad == "late":
        x["taken"]["ms"] -= 20
    elif bad == "clock":
        x["taken"]["epoch"] = 7
    elif bad == "key":
        x["launch"] = "other"
    elif bad == "independence":
        doc["readings"][1]["known_stationary"] = False
    elif bad == "units":
        doc["units"] = "degrees"
    elif bad == "stray":
        doc["pose"] = []
    elif bad == "origin":
        doc["origin"] = "calibrated"
    elif bad == "metadata":
        doc["launch"]["calibration"] = "different"
    with pytest.raises(ValueError):
        A.review(canonical(doc))


def test_reference_must_be_separate_aligned_and_complete(capture):
    raw, ref, v = prepared(capture)
    report = canonical(v) + b"\n"
    for k, a in (
        ("source", "wheels"),
        ("independent", False),
        ("origin", "recorded"),
        ("key", "other"),
        ("readings", []),
        ("readings", [ref["readings"][1]] * 2),
    ):
        with pytest.raises(ValueError):
            B.score(raw, report, canonical(dict(ref, **{k: a})))
    ref["readings"][-1]["valid"] = False
    with pytest.raises(ValueError):
        B.score(raw, report, canonical(ref))
