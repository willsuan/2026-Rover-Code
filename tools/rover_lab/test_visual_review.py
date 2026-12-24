"""Pairing, fallback and disjoint survey checks for a camera rate recording."""

import copy
from pathlib import Path
import subprocess
import sys

import cv2
import pytest

import make_visual_fixture as fixture
import visual_review as V
from rover_replay.records import parse, canonical, digest
from visual_motion import profile as P


@pytest.fixture(scope="module")
def recording():
    cv2.setNumThreads(1)
    return fixture.specimen(357, "clean", "none", blocks=5)


def encode(doc):
    return canonical(doc) + b"\n"


def change(recording, mutate):
    out = recording.copy()
    body = parse(out["body.json"])
    spec = parse(out["frames/run.json"])
    mutate(body, spec)
    out["frames/run.json"] = encode(spec)
    body["camera_sha256"] = digest(out["frames/run.json"])
    out["body.json"] = encode(body)
    return out


def test_profile_and_cold_reader(tmp_path, recording):
    fixture.write(tmp_path, recording)
    script = Path(__file__).with_name("visual_review.py")
    subprocess.run(
        [
            sys.executable,
            "-B",
            str(script),
            str(tmp_path),
            str(tmp_path / "review.json"),
        ],
        check=True,
    )
    doc = V.review(tmp_path)
    assert doc["camera_profile"] == P.PROFILE and doc["missing"] == 0
    assert (tmp_path / "review.json").read_bytes() == encode(doc)
    assert doc["intervals"] == 5
    with pytest.raises(ValueError):
        P.decode(P.PATH.read_bytes() + b" ")
    with pytest.raises(ValueError):
        V.score(tmp_path, encode(dict(doc, missing=1)), recording["reference.json"])


def test_calibration_change_disables_gate(tmp_path, recording):
    def alter(body, spec):
        body["body_from_optical"][0][-1] += 0.01

    fixture.write(tmp_path, change(recording, alter))
    doc = V.review(tmp_path)
    assert doc["method"] == "guard" and doc["camera_profile"] is None
    assert all("corrected" not in row["observer"] for row in doc["blocks"])


@pytest.mark.parametrize(
    "fault",
    [
        "serial",
        "payload_changed",
        "order",
        "late",
        "pair_clock",
        "frame",
        "reset",
        "clock_bound",
        "rate_digest",
        "reused_sample",
        "body",
        "rig",
        "nan",
        "gyro",
        "gyro_zero",
        "healthy",
        "stationary",
        "first",
        "count",
        "origin",
        "bias",
        "payload",
    ],
)
def test_invalid_join_has_no_estimate(tmp_path, recording, fault):
    def alter(body, spec):
        pair = body["pairs"][2]
        image = spec["observations"][2]
        rate = body["gyro"][110]
        if fault == "serial":
            spec["serial"] = "fixture-cameras "
        if fault == "payload_changed":
            image["file"] = "wrong.npz"
        if fault == "order":
            body["pairs"].reverse()
        if fault == "late":
            image["ready_ns"] += 100 * V.MS
        if fault == "pair_clock":
            image["left_ns"] += 900000
            image["right_ns"] += 900000
        if fault == "frame":
            image["frame"] = "wrong"
        if fault == "reset":
            image["epoch"] += 1
        if fault == "clock_bound":
            image["clock_bound_ns"] = 1000001
        if fault == "rate_digest":
            body["rates_sha256"] = "other"
        if fault == "reused_sample":
            pair["sample"] = image["sample"] = body["pairs"][0]["sample"]
        if fault == "body":
            body["axes"] = "right"
        if fault == "rig":
            body["body_from_optical"][0][0] = 1.0
        if fault == "nan":
            rate["rad_s"][2] = None
        if fault == "gyro":
            rate["taken"]["ms"] += 1
        if fault == "gyro_zero":
            body["gyro"].pop(0)
        if fault == "healthy":
            rate["healthy"] = False
        if fault == "stationary":
            rate["known_stationary"] = True
        if fault == "first":
            body["up_at_rest"] = [1, 0, 0]
        if fault == "count":
            body["pairs"].pop()
        if fault == "origin":
            body["origin"] = "recorded"
        if fault == "bias":
            for item in body["gyro"][:100]:
                item["rad_s"][0] = 0.06
        if fault == "payload":
            pair["sha256"] = "a" * 64

    fixture.write(tmp_path, change(recording, alter))
    with pytest.raises(ValueError):
        V.review(tmp_path)


def test_single_explicit_gap_disables_both_intervals(tmp_path, recording):
    def alter(body, spec):
        body["pairs"][2] = None
        del spec["observations"][2]

    fixture.write(tmp_path, change(recording, alter))
    doc = V.review(tmp_path)
    assert doc["missing"] == 2
    for j in (1, 2):
        x = doc["blocks"][j]["observer"]
        assert x["corrected"]["velocity"] == x["local"]["velocity"]
        assert not any(x["corrected"]["available"])
    assert all(
        any(doc["blocks"][j]["observer"]["corrected"]["available"]) for j in (0, 3, 4)
    )


def test_reference_is_external_and_unused_for_estimation(tmp_path, recording):
    root = tmp_path / "trial"
    data = recording.copy()
    ref = parse(data.pop("reference.json"))
    fixture.write(root, data)
    raw = encode(V.review(root))
    score = V.score(root, raw, encode(ref))
    assert score["origin"] == "synthetic" and score["missing"] == 0
    for key, value in (
        ("key", "unrelated"),
        ("source", "inertial-fixture"),
        ("source", "fixture-cameras"),
        ("independent", False),
    ):
        with pytest.raises(ValueError):
            V.score(root, raw, encode({**ref, key: value}))
    unaligned = copy.deepcopy(ref)
    unaligned["readings"][1]["taken_ms"] += 1
    with pytest.raises(ValueError):
        V.score(root, raw, encode(unaligned))
    assert encode(V.review(root)) == raw
