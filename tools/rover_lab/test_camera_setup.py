"""A matching floor plane cannot validate the full mount transform."""

import io
import numpy as np
import sys
from pathlib import Path
import subprocess
import cv2
import pytest
from rover_replay.records import canonical, digest, parse
from ground_motion import rig_profile
import camera_setup as C
import make_setup_fixture as F
import make_visual_fixture as frames


@pytest.fixture(scope="module")
def hidden():
    cv2.setNumThreads(1)
    return F.specimen(357, "yaw", blocks=3)


@pytest.fixture(scope="module")
def blind():
    return frames.specimen(357, "blind", "six", blocks=3)


def test_survey_witness_and_repeated_review(tmp_path, hidden):
    frames.write(tmp_path, hidden)
    a = C.review(
        tmp_path,
        level=True,
        survey_data=hidden["mount.json"],
        left_frame="left-optical",
    )
    assert (
        a["profile_match"]
        and not a["hardware_authorized"]
        and not a["calibration_changed"]
    )
    assert a["delivered"] == a["opportunities"] == 4
    got = a["independent_survey"]
    assert all(x["comparison"] == "within" for x in a["plane"]["tests"].values())
    assert got["survey"]["reviewable"]
    assert got["declared_to_survey"]["rotation_vector_rad"][2] > 0.070
    assert got["declared_to_survey"]["examples"][1]["center_m"] > 0.18
    assert C.review(tmp_path)["plane"] is None
    assert C.review(tmp_path, level=True)["plane"] == a["plane"]
    script = Path(C.__file__)
    output = tmp_path / "check.json"
    command = [
        sys.executable,
        "-B",
        str(script),
        str(tmp_path),
        str(output),
        "--level-surface",
        "--survey",
        str(tmp_path / "mount.json"),
        "--left-frame",
        "left-optical",
    ]
    subprocess.run(command, check=True)
    assert canonical(a) + b"\n" == output.read_bytes()
    subprocess.run([*command, "--verify"], check=True)


def test_changed_calibration_suppresses_stationary_comparison(tmp_path, hidden):
    read = parse(hidden["body.json"])
    read["body_from_optical"][0][-1] += 0.01
    frames.write(tmp_path, {**hidden, "body.json": canonical(read)})
    a = C.review(tmp_path, level=True)
    assert a["plane"] is None and a["unavailable"] == "outside reference profile"


def test_blind_no_borrowed_exposure(tmp_path, blind, hidden):
    frames.write(tmp_path, blind)
    assert C.review(tmp_path, level=True)["unavailable"] == "missing stationary pair"
    folder = tmp_path / "missing"
    b = parse(hidden["body.json"])
    b["pairs"][0] = None
    c = parse(hidden["frames/run.json"])
    c["observations"] = c["observations"][1:]
    b["camera_sha256"] = digest(canonical(c))
    frames.write(
        folder, {**hidden, "body.json": canonical(b), "frames/run.json": canonical(c)}
    )
    view = C.review(folder, level=True)
    assert view["delivered"] == 3 and view["plane"] is None


@pytest.mark.parametrize(
    "key",
    [
        "serial",
        "calibration",
        "frame",
        "reference",
        "origin",
        "alias",
        "intrinsics",
        "reused",
        "missing",
    ],
)
def test_disallowed_survey_associations(tmp_path, hidden, key):
    frames.write(tmp_path, hidden)
    doc = parse(hidden["mount.json"])
    frame = "left-optical"
    if key == "alias":
        frame = None
    elif key == "intrinsics":
        doc["camera"]["fx"] += 0.1
    elif key == "reused":
        doc["groups"][1]["source_sha256"] = parse(hidden["body.json"])["pairs"][0][
            "sha256"
        ]
    elif key != "missing":
        doc[key] = {"origin": "recorded", "reference": "arm_base"}.get(key, "wrong")
    with pytest.raises(ValueError):
        C.review(
            tmp_path,
            survey_data=None if key == "missing" else canonical(doc),
            left_frame=frame,
        )


def test_recheck_last_payload_and_pinned_profile(tmp_path, hidden):
    frames.write(tmp_path, hidden)
    last = parse(hidden["frames/run.json"])["observations"][-1]["file"]
    (tmp_path / "frames" / last).write_bytes(b"changed camera")
    with pytest.raises(ValueError, match="stereo payload"):
        C.review(tmp_path, level=True)
    with pytest.raises(ValueError, match="stationary"):
        rig_profile.decode(rig_profile.PATH.read_bytes() + b" ")


def test_bad_check_group_never_refits_mount(tmp_path, hidden):
    frames.write(tmp_path, hidden)
    doc = parse(hidden["mount.json"])

    def trial():
        return C.review(
            tmp_path, survey_data=canonical(doc), left_frame="left-optical"
        )["independent_survey"]

    nominal = trial()
    for g in doc["groups"]:
        if g["split"] == "check":
            g["axial_m"] = [None] * 4
    missing = trial()
    assert nominal["declared_to_survey"] == missing["declared_to_survey"]
    assert not missing["survey"]["reviewable"]
    assert "depth_coverage" in missing["survey"]["holds"]


@pytest.mark.parametrize("pattern", ["constant", "edge", "noise", "left_only"])
def test_missing_ground_texture_is_explicitly_unknown(tmp_path, hidden, pattern):
    body = parse(hidden["body.json"])
    path = "frames/" + parse(hidden["frames/run.json"])["observations"][0]["file"]
    rng = np.random.default_rng(1084)
    with np.load(io.BytesIO(hidden[path])) as pair:
        left, right = pair["left"], pair["right"]
    for image in [right] if pattern == "left_only" else (left, right):
        image[:] = 123
        if pattern == "edge":
            image[62:] = 160
        if pattern == "noise":
            image[:] = np.round(rng.normal(123.0, 4.0, image.shape)).astype(np.uint8)
    buf = io.BytesIO()
    np.savez_compressed(buf, left=left, right=right)
    body["pairs"][0]["sha256"] = digest(buf.getvalue())
    frames.write(
        tmp_path, {**hidden, path: buf.getvalue(), "body.json": canonical(body)}
    )
    v = C.review(
        tmp_path,
        level=True,
        survey_data=hidden["mount.json"],
        left_frame="left-optical",
    )
    assert v["surface_support"]["informative"] is False
    assert v["unavailable"] == "insufficient distributed texture"
    assert v["plane"] is None
    assert v["independent_survey"]["survey"]["reviewable"]
    assert not v["hardware_authorized"]
