"""End-to-end checks with measured transforms, lost frames and sealed reports."""

import cv2
import numpy as np
import pytest

from rover_replay.records import canonical, digest, parse
from stereo_odometry import motion
from stereo_odometry.window import stream
from stereo_quality.data import Images, Stereo
import make_stereo_fixture as plane
import make_visual_fixture as fixture
import window_review as W


@pytest.fixture(scope="module")
def run():
    return fixture.specimen(357, "clean", "none", blocks=6)


def record(folder, doc):
    path = folder / "review.json"
    W.drive.save(path, doc, False)
    return path


def test_six_dof_mount_lever_arm():
    extrinsic = motion.transform(
        cv2.Rodrigues(np.array([1.4, 0.1, 1.1]))[0], [0.31, -0.1, 0.4]
    )
    body = motion.transform(cv2.Rodrigues(np.array([0.02, -0.04, 0.5]))[0], np.zeros(3))
    camera = motion.invert(extrinsic) @ body @ extrinsic
    assert np.linalg.norm(camera[:3, 3]) > 0.1
    np.testing.assert_allclose(
        stream.optical_to_body(camera, extrinsic), body, atol=1.0e-12
    )


def test_complete_and_private_reference(tmp_path, run):
    fixture.write(tmp_path, run)
    ref = tmp_path / "reference.json"
    ref.rename(tmp_path / "held.json")
    doc = W.review(tmp_path)
    assert doc["accepted"] == 6 and doc["connected"] == [{"first": 0, "last": 6}]
    assert doc["blocks"][4]["window"]["poses"] == 5
    assert doc["blocks"][4]["window"]["long_tracks"] > 0
    path = record(tmp_path, doc)
    report = W.score(tmp_path, path, tmp_path / "held.json")
    for result in report["methods"].values():
        assert result["complete"] and result["end_m"] < 0.05
    path.write_bytes(path.read_bytes() + b"\n")
    with pytest.raises(ValueError, match="changed window"):
        W.score(tmp_path, path, tmp_path / "held.json")


@pytest.mark.parametrize("slot", [0, 2, 6])
def test_loss_has_no_terminal_pose(tmp_path, run, slot):
    files = dict(run)
    body = parse(files["body.json"])
    spec = parse(files["frames/run.json"])
    body["pairs"][slot] = None
    spec["observations"].pop(slot)
    files["frames/run.json"] = canonical(spec)
    body["camera_sha256"] = digest(files["frames/run.json"])
    files["body.json"] = canonical(body)
    fixture.write(tmp_path, files)
    doc = W.review(tmp_path)
    score = W.score(tmp_path, record(tmp_path, doc), tmp_path / "reference.json")
    for result in score["methods"].values():
        assert result["end_m"] is None and result["heading_rad"] is None
        assert result["prefix"] == max(0, slot - 1)
    if slot < 6:
        assert doc["blocks"][slot]["reason"] == "restart"
        assert doc["blocks"][slot + 1]["window"]["poses"] == 2
    assert doc["missing"] == (2 if slot == 2 else 1)
    if slot:
        assert doc["blocks"][slot - 1]["optical"] is None


def test_all_rows_in_reference_checked_after_break(tmp_path, run):
    files = dict(run)
    body = parse(files["body.json"])
    spec = parse(files["frames/run.json"])
    spec["observations"] = []
    body["pairs"] = [None] * 7
    files["frames/run.json"] = canonical(spec)
    body["camera_sha256"] = digest(files["frames/run.json"])
    files["body.json"] = canonical(body)
    ref = parse(files["reference.json"])
    ref["readings"][-1]["taken_ms"] += 1
    files["reference.json"] = canonical(ref)
    fixture.write(tmp_path, files)
    doc = W.review(tmp_path)
    assert doc["accepted"] == 0 and doc["connected"] == []
    with pytest.raises(ValueError, match="clock"):
        W.score(tmp_path, record(tmp_path, doc), tmp_path / "reference.json")


def test_standalone_uses_real_dimensions_and_checks_timeline(tmp_path):
    folder = tmp_path / "frames"
    plane.generate(folder)
    doc = W.review(folder, rectified=True)
    assert doc["intrinsics"]["width"] == 640
    assert doc["camera"] == "fixture" and "body_from_optical" not in doc
    assert all(i["body"] is None for i in doc["blocks"])
    reasons = [i["reason"] for i in doc["blocks"]]
    assert reasons[1:5] == ["skew", "stereo_identity", "expired", "restart"]
    assert reasons[7:] == ["clock_reset", "clock_reset"]


def empty():
    cam = Stereo(128, 80, 70.0, 61.0, 39.0, 1.0, 0.22, 32)
    return Images(cam, np.zeros(cam.shape, np.uint8), np.zeros(cam.shape, np.uint8))


def test_recycled_buffer_and_mask():
    image = empty()
    reader = stream.Reader(image.camera, usable_rows=60)
    image.left[60:] = 135
    reader.update(0, 10000000, image)
    image.left[:] = 100
    assert not reader._last.left.any() and not reader._last.left.flags.writeable
    assert reader.update(1, 110000000, empty()).reason == "insufficient_tracks"


def test_uncertain_order_gap_and_failed_sequence():
    im = empty()
    s = stream.Reader(im.camera)
    s.update(0, 100000, im, bound_ns=5000)
    assert s.update(1, 108000, im, bound_ns=3000).reason == "interval_uncertain"
    assert s.update(2, 3000108001, im).reason == "capture_gap"
    s.update(3, loss="missing")
    with pytest.raises(ValueError, match="time"):
        s.update(4, 3000108001, im)
    with pytest.raises(ValueError, match="aborted"):
        s.update(4, 3000208001, im)


def test_no_implicit_loss():
    im = empty()
    with pytest.raises(ValueError, match="skipped"):
        stream.Reader(im.camera).update(1, 100000, im)
    with pytest.raises(ValueError, match="availability"):
        stream.Reader(im.camera).update(0)
    with pytest.raises(ValueError, match="availability"):
        stream.Reader(im.camera).update(0, 100000, im, loss="late")


def test_accelerated_diagnostics_agree(tmp_path, run):
    pytest.importorskip("_stereo_window")
    fixture.write(tmp_path, run)
    doc = W.review(tmp_path)
    fast = W.review(tmp_path, accelerated=True)
    assert fast["accelerated"] and "_stereo_window" in fast["backend"]
    assert fast["connected"] == doc["connected"] and fast["refused"] == doc["refused"]
    for a, b in zip(fast["blocks"], doc["blocks"], strict=True):
        assert a["support"] == b["support"]
        np.testing.assert_allclose(
            a["body"]["rolling"], b["body"]["rolling"], rtol=0, atol=1.0e-9
        )
    p = record(tmp_path, fast)
    score = W.score(tmp_path, p, tmp_path / "reference.json", accelerated=True)
    assert score["methods"]["rolling"]["complete"]
    with pytest.raises(ValueError, match="changed"):
        W.score(tmp_path, p, tmp_path / "reference.json")
