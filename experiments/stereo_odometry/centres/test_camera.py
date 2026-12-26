"""Synthetic fixtures for centring, clocks and correspondence identity."""

from copy import deepcopy
from dataclasses import replace
import sys
from types import SimpleNamespace

import cv2
import numpy as np
import pytest

from stereo_quality.data import Images
from study_io import opencv

from ..devon import CAMERA
from ..exposure_transfer import capture
from ..sparse import Tracks
from . import camera, parity, recording


def texture(offset=0):
    rng = np.random.default_rng(369)
    coarse = rng.integers(30, 225, size=(192, 256), dtype="u1")
    left = np.roll(
        cv2.resize(coarse, (512, 384), interpolation=cv2.INTER_CUBIC), offset, 1
    )
    return Images(CAMERA, left, np.roll(left, -14, 1))


def tracks(n):
    x = np.arange(n, dtype=float)
    p = np.column_stack((110 + x, 80 + 2 * x))
    return Tracks(p, p + [1.0, 2.0], x + 10, x + 11, np.zeros(n))


def test_rotation_inversion_skips_spatial_duplicates_and_far_matches():
    p = np.array([[10.1, 20.2], [10.4, 20.2], [20.0, 70.0], [130.0, 85.0]])
    q = parity.BORDER - p + [0.8, 0.5]
    q[-1, 0] += 5
    d = np.eye(4, dtype=np.float32)
    measured = parity.offsets(p, q, d, d)
    np.testing.assert_allclose(measured, [[0.4, 0.25], [0.4, 0.25]])
    assert parity.offsets(p[:1], q[:1], d[:1], d[:1]).shape == (0, 2)


def test_detector_rotation_residuals_in_an_original_texture():
    opencv.serial()
    raw = texture().left
    for precise in (False, True):
        summary = parity.summarize([raw], 0.625, precise)
        assert summary.measured == 1 and summary.features > 20
        np.testing.assert_allclose(
            summary.median, [summary.expected] * 2, atol=5e-4, rtol=0
        )
    blank = parity.summarize([np.zeros_like(raw)], 1.0, False)
    assert blank.measured == blank.features == 0 and blank.median is None


def test_offsets_apply_only_to_rays_and_follow_actual_dimensions():
    setting = camera.Centres(0.25, -0.25)
    offset = setting.offset(0.625)
    np.testing.assert_array_equal(offset, [0.4, -0.4])
    np.testing.assert_allclose(setting.offset(0.63), [128 / 323, -96 / 242])
    before = tracks(15)
    after = camera.corrected(before, offset)
    np.testing.assert_array_equal(after.left, before.left - offset)
    np.testing.assert_array_equal(after.next_left, before.next_left - offset)
    assert after.disparity is before.disparity
    assert after.next_disparity is before.next_disparity
    np.testing.assert_array_equal(before.left, tracks(15).left)
    with pytest.raises(ValueError):
        camera.Centres(float("nan"), 0.0)
    with pytest.raises(ValueError):
        camera.Centres(0.25, 0.25, precise=True)


def test_recovered_pair_gets_full_scale_and_preserves_earlier_keys():
    inputs = texture()
    detector = camera.Detector(camera.TRIALS["rays"])
    low, high = tracks(9), tracks(20)
    detector.coarse = SimpleNamespace(match=lambda *a: low)
    detector.large = SimpleNamespace(match=lambda *a: high)
    full = detector(inputs, inputs)
    np.testing.assert_array_equal(full.left, high.left - 0.25)
    assert detector.original is high
    assert detector.substitutions == detector.attempts == 1
    detector.large = SimpleNamespace(match=lambda *a: low)
    second = detector(inputs, inputs)
    np.testing.assert_allclose(second.left, low.left - 0.4)
    assert detector.original is low
    assert detector.substitutions == 1 and detector.attempts == 2
    np.testing.assert_array_equal(full.left, tracks(20).left - 0.25)


def test_sampling_variant_keeps_descriptor_locations_unchanged(monkeypatch):
    observed = []

    def sample(left, right, points, span, offset, interp):
        observed.append(points)
        return np.arange(len(points), dtype=float) + 9

    fake = SimpleNamespace(disparities=sample)
    monkeypatch.setitem(sys.modules, "_stereo_patch", fake)
    p = tracks(30).left.astype("f4")
    extractor = SimpleNamespace(
        extract=lambda *a: (p, None), options=SimpleNamespace(interpolate=False)
    )
    frame = camera.SampleFrame(texture(), extractor, 30, np.array([0.4, 0.4]))
    ids = np.array([1, 10, 20])
    a = frame.disparity(ids)
    b = frame.disparity(ids)
    np.testing.assert_allclose(observed[0], p[ids].astype(float) - 0.4)
    np.testing.assert_array_equal(frame.p, p)
    np.testing.assert_array_equal(a, b)
    assert frame.hits == 3 and len(observed) == 1


def test_centred_reader_does_not_bridge_missing_or_blank_exposures():
    sensor = camera.Reader(camera.TRIALS["rays"])
    source = texture()
    assert sensor.update(0, 100, source)[0].reason == "initial"
    assert sensor.update(1, 200, None)[0].reason == "absent"
    assert sensor.update(2, 300, source)[0].reason == "restart"
    white = replace(source, right=np.full_like(source.right, 255))
    assert sensor.update(3, 400, white)[0].reason == "unusable"
    assert sensor.update(4, 500, source)[0].reason == "restart"
    assert sensor.update(5, 4_000_000_000, source)[0].reason == "capture_gap"
    with pytest.raises(ValueError, match="clock"):
        sensor.update(6, 5, None)
    with pytest.raises(ValueError, match="aborted"):
        sensor.update(6, 5_000_000_000, source)


def test_stock_reproduces_the_previous_reader_and_ray_matches_have_a_receipt():
    pytest.importorskip("_stereo_patch")
    pytest.importorskip("_stereo_window")
    opencv.serial()
    frames = [(100 + i, (i + 1) * 100_000, texture(i)) for i in range(4)]
    prior = capture.run(frames, "adaptive").evidence()
    baseline = recording.run(frames, camera.TRIALS["stock"]).evidence()
    recording.compare(baseline, prior, camera.TRIALS["stock"])
    assert baseline["observations"] == prior["observations"]
    rays = recording.run(frames, camera.TRIALS["rays"]).evidence()
    recording.compare(rays, prior, camera.TRIALS["rays"])
    assert rays["before"] == baseline["before"]
    assert rays["observations"][1]["observations"] != rays["before"][1]
    assert all(a.left.flags.writeable and a.right.flags.writeable for _, _, a in frames)
    bad = deepcopy(rays)
    bad["before"][2] = "0" * 64
    with pytest.raises(ValueError, match="changed matches"):
        recording.compare(bad, prior, camera.TRIALS["rays"])
    with pytest.raises(ValueError, match="unmodified"):
        recording.compare(rays, prior, camera.TRIALS["stock"])


def test_reference_loader_refuses_unrelated_sections_and_conditions(tmp_path):
    for section in (4, 18, 5, 11):
        with pytest.raises(ValueError, match="section"):
            recording.reference(tmp_path, tmp_path, section, "original")
    for section in (8, 21):
        with pytest.raises(ValueError, match="exposure"):
            recording.reference(tmp_path, tmp_path, section, "asymmetric")
