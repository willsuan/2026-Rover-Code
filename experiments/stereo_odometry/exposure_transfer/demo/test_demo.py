"""Camera-only fixtures for simulated stereo geometry and the offline review."""

from dataclasses import asdict
from types import SimpleNamespace

import numpy as np
import pytest

from rover_replay.records import canonical, digest
from stereo_quality.data import Images
from study_io import opencv

from ... import motion, sparse
from ...devon import CAMERA
from ...window.capture import Pair
from .. import capture
from . import generate as g
from . import review


def texture(i=0):
    rng = np.random.default_rng(463)
    left = np.roll(rng.integers(20, 230, CAMERA.shape, dtype=np.uint8), i, 1)
    return Images(CAMERA, left, np.roll(left, -17, 1))


def test_identical_light_for_identical_input_and_fixed_opening():
    first, second = texture(), texture()
    assert g.lighting(first, 2, "original") is first
    for view in ("glare", "asymmetric", "veil"):
        a = g.lighting(first, 15, view)
        b = g.lighting(second, 15, view)
        np.testing.assert_array_equal(a.left, b.left)
        np.testing.assert_array_equal(a.right, b.right)
        assert not np.array_equal(a.left, first.left)
    np.testing.assert_array_equal(first.left, texture().left)

    def lens(mean, clip=0.01, sd=90):
        return dict(mean=mean, clip=clip, sd=sd)

    samples = [
        [lens(123), lens(120, clip=0.99)],
        [lens(11), lens(210)],
        [lens(79, sd=2), lens(141)],
    ]
    assert [g.focus(view, samples) for view in g.VIEWS] == [1, 0, 1, 2, 12]
    with pytest.raises(ValueError, match="unknown"):
        g.lighting(first, 1, "unavailable")


def test_step_error_uses_previous_optical_frame_and_3d_vector():
    rotation = np.array([[0.0, 0.0, 1.0], [0.0, 1.0, 0.0], [-1.0, 0.0, 0.0]])
    a = motion.transform(rotation, [2.3, 1.6, 4.8])
    step = motion.transform(np.eye(3), [0.05, -0.02, 0.23])
    b = a @ step
    assert g.translation_error(a, b, step) == pytest.approx(0, abs=1e-10)
    measured = step.copy()
    measured[:3, 3] += [0.003, 0.004, 0.0]
    assert g.translation_error(a, b, measured) == pytest.approx(5.0)
    assert g.translation_error(a, b, motion.invert(step)) > 400


def test_displayed_matches_are_the_estimator_support_in_the_current_view():
    u, v = np.meshgrid([80, 160, 240, 320, 400, 480], [55, 130, 205, 280])
    left = np.column_stack((u.flat, v.flat)).astype(float)
    disparity = np.full(len(left), 15.0)
    pose = motion.transform(np.eye(3), [CAMERA.baseline_m / 4, 0.0, 0.0])
    following = left - [3.75, 0.0]
    d = disparity.copy()
    d[:3] = [np.nan, 16.4, 15.6]
    following[3, 0] += 2.03
    tracks = sparse.Tracks(left, following, disparity, d, np.zeros(len(d)))
    est = motion.screen(CAMERA, tracks, motion.invert(pose), "test")
    assert est.stereo_inliers == 21
    status = dict(transform=pose, accepted=True, stereo_inliers=est.stereo_inliers)
    result = SimpleNamespace(accepted=True, pair=Pair(1, g.STEP_US, tracks, status))
    shown = g.support(result)
    assert shown.shape == (21, 3)
    np.testing.assert_allclose(shown[0], [236.25, 55, 15.6])
    assert g.support(SimpleNamespace(accepted=False)).shape == (0, 3)
    status["stereo_inliers"] += 1
    with pytest.raises(ValueError, match="disagree"):
        g.support(result)


def test_marks_preserve_unavailable_surfaces_and_reject_bad_coordinates():
    ref = np.zeros(CAMERA.shape)
    ref[8, 42] = 15.7998
    points = np.array([[41.71, 8.42, 15.6912], [100.1, 90.0, 4.0]])
    assert g.marks(points, ref) == [
        [41710, 8420, 15691, 15800],
        [100100, 90000, 4000, 0],
    ]
    for bad in (
        [0.0, 40.0, 11.0],
        [100.0, 80.0, -1.0],
        [911.0, 9.0, 8.0],
        [56.0, np.nan, 2.0],
    ):
        with pytest.raises(ValueError, match="invalid"):
            g.marks(np.array([bad]), ref)
    ref[8, 42] = np.nan
    with pytest.raises(ValueError, match="rendered"):
        g.marks(points, ref)


def test_missing_versus_uniform_pair_and_no_motion_through_restarts():
    opencv.serial()
    stills = g.Stills()
    source = texture()
    white = g.lighting(source, 11, "outages")
    missing = g.lighting(source, 28, "outages")
    assert missing is None
    assert white.left is source.left and np.all(white.right == 255)
    assert stills.pair(white) != stills.pair(source)
    stream = [source, white, source, missing, source]
    seq = g.estimate(stream, "adaptive", stills)
    assert [s.state for s in seq] == [
        "original",
        "unusable",
        "original",
        "absent",
        "original",
    ]
    assert [s.row["reason"] for s in seq] == [
        "initial",
        "unusable",
        "restart",
        "absent",
        "restart",
    ]
    assert seq[1].images is None and seq[3].images is None
    assert seq[2].images == seq[4].images == stills.pair(source)
    truth = [(np.eye(4), np.zeros(CAMERA.shape))] * 5
    metrics = g.describe("adaptive", stream, seq, truth, stills)
    assert metrics["intervals"] == 4 and metrics["accepted"] == 0
    assert metrics["median_mm"] is metrics["worst_mm"] is None
    assert all(not s["matches"] and s["error_mm"] is None for s in metrics["samples"])


def test_same_predictions_as_the_frozen_replay_before_display_and_scoring():
    pytest.importorskip("_stereo_window")
    pytest.importorskip("_stereo_patch")
    opencv.serial()
    pairs = [texture(i) for i in range(4)]
    stream = [(i, (i + 1) * g.STEP_US, p) for i, p in enumerate(pairs)]
    expected = capture.run(stream, "adaptive")
    stills = g.Stills()
    actual = g.estimate(pairs, "adaptive", stills)
    assert all(p.left.flags.writeable and p.right.flags.writeable for p in pairs)
    assert expected.rows == [r.row for r in actual]
    assert expected.states == [r.state for r in actual]
    assert all(r.row["accepted"] for r in actual[1:])
    truth = [(np.eye(4), np.full(CAMERA.shape, 17.0))] * len(pairs)
    first = g.describe("adaptive", pairs, actual, truth, stills)
    truth[-1] = (motion.transform(np.eye(3), [0.97, 0.0, 0.0]), np.zeros(CAMERA.shape))
    second = g.describe("adaptive", pairs, actual, truth, stills)
    assert first["digest"] == second["digest"]
    assert first["worst_mm"] < second["worst_mm"]
    assert second["samples"][-1]["matches"][0][3] == 0
    assert first["samples"][-1]["matches"][0][3] == 17000
    with pytest.raises(ValueError, match="different display"):
        g.describe("adaptive", [pairs[1], *pairs[1:]], actual, truth, stills)


def test_tampered_measurements_are_never_an_accepted_zero():
    item = dict(
        error_mm=0.1, matches=[[50000, 70000, 12700, 8000]] * 8, tracks=9, accepted=True
    )
    assert review.measurement_ok(item)
    for edit in (
        dict(error_mm=None),
        dict(error_mm=-1.0),
        dict(accepted=False),
        dict(tracks=7),
        dict(matches=[]),
    ):
        assert not review.measurement_ok(item | edit)
    assert not review.mark_ok([10, 2000, 500, 0])
    assert not review.mark_ok([50, 2000, 1, True])
    assert not review.mark_ok([5000, 2000, 1, -1])
    assert review.measurement_ok(
        dict(error_mm=None, accepted=False, tracks=5, matches=[])
    )


def test_assembly_validates_the_scene_and_totals(monkeypatch, tmp_path):
    """A tiny run uses the real generator and readers without any archive."""
    opencv.serial()
    monkeypatch.setattr(g, "implementation", lambda: {"fixture": "self-contained"})
    monkeypatch.setattr(g, "COUNT", 3)
    monkeypatch.setattr(g, "BLANK", (0, 1))
    monkeypatch.setattr(g, "MISSING", (2,))
    monkeypatch.setattr(g, "VIEWS", ("outages",))
    inputs = [texture(i) for i in range(g.COUNT)]
    truth = [(np.eye(4), np.zeros(CAMERA.shape))] * len(inputs)
    monkeypatch.setattr(g, "render", lambda: (inputs, truth))
    monkeypatch.setattr(g.timing, "preflight", opencv.serial)
    key = g.run(tmp_path)
    assert g.run(tmp_path, verify=True) == key
    out = tmp_path / "inspect.html"
    first = review.run(tmp_path, out)
    assert review.run(tmp_path, out, verify_only=True) == first
    doc = g.build()
    review.verify(doc)
    where = doc["groups"]["outages"]["methods"]["adaptive"]
    where["accepted"] = 1
    with pytest.raises(ValueError, match="totals"):
        review.verify(doc)
    where["accepted"] = 0
    where["samples"][2]["state"] = "unusable"
    with pytest.raises(ValueError, match="inconsistent"):
        review.verify(doc)
    where["samples"][2]["state"] = "absent"
    doc["camera"] = asdict(CAMERA) | dict(f_px=100.0)
    with pytest.raises(ValueError, match="simulation"):
        review.verify(doc)
    manifest = tmp_path / "manifest.json"
    manifest.write_bytes(canonical(dict(payload="different")))
    with pytest.raises(ValueError, match="changed"):
        review.run(tmp_path, out, verify_only=True)


def test_jpeg_dedup_embedded_metadata_and_immutable_export(tmp_path):
    stills = g.Stills()
    pair = texture()
    assert stills.pair(pair) == stills.pair(texture()) == [0, 1]
    assert len(stills.pictures) == len(stills.lookup) == 2
    with pytest.raises(ValueError, match="wrong display"):
        stills.store(np.zeros((20, 10), np.uint8))
    hidden = "</script><img src=unexpected>"
    page = review.render(dict(pictures=stills.pictures, name=hidden), "d" * 64)
    assert all(
        token not in page
        for token in [
            hidden.encode(),
            b"__ATLAS__",
            b"__METADATA__",
            b"/* SCRIPT */",
            b"/* STYLE */",
        ]
    )
    assert b"connect-src 'none'" in page and page.count(b"data:image/jpeg;base64,") == 2
    assert b"<script src=" not in page
    for invalid in [
        hidden,
        "https://example.invalid/",
        "data:image/jpeg;base64,AA</script>",
    ]:
        with pytest.raises(ValueError, match="invalid display image"):
            list(review.atlas([invalid]))
    path = tmp_path / "standalone.html"
    assert g.save(path, page) == digest(page) == g.save(path, page, True)
    with pytest.raises(ValueError, match="different synthetic data"):
        g.save(path, page + b"!", True)
    with pytest.raises(ValueError, match="immutable"):
        g.save(path, page + b"!")


def test_compact_storage_changes_only_display_pixels_and_codec():
    import json
    from base64 import b64decode
    import cv2

    opencv.serial()
    if not cv2.haveImageWriter(".webp"):
        pytest.skip("optional WebP display compression unavailable")
    stills = g.Stills()
    stills.pair(texture())
    data = dict(pictures=stills.pictures, matches=[[43010, 22009, 20030, 20999]])
    source = canonical(data)

    def record(compact):
        html = review.render(data, digest(source), compact=compact)
        body = html.split(b'<script id="metadata" type="application/json">', 1)[1]
        return json.loads(body.split(b"</script>", 1)[0])

    normal = record(False)
    compact = record(True)
    assert normal.pop("display") == "JPEG"
    assert compact.pop("display") == "WebP"
    assert compact == normal and canonical(data) == source
    uri = review.portable(stills.pictures[0])
    assert uri.startswith("data:image/webp;base64,")
    raw = b64decode(uri.split(",")[1])
    b = cv2.imdecode(np.frombuffer(raw, np.uint8), cv2.IMREAD_GRAYSCALE)
    assert b.shape == CAMERA.shape
