"""The standalone preflight reader accepts only saved measurement inputs."""

from types import SimpleNamespace

import numpy as np
import pytest

from . import camera


def test_extra_data_and_malformed_inputs(tmp_path):
    path = tmp_path / "frame.npz"
    saved = dict(
        pair=np.zeros((2, 120, 192), "u1"),
        measured=np.zeros(3),
        route=np.array([2.8, 0.0, 0.0]),
    )
    np.savez(path, **saved, true_boxes=np.zeros((1, 5)))
    with pytest.raises(ValueError, match="expected pair"):
        camera.read(path)
    np.savez(path, **saved)
    route, measured, pair = camera.read(path)
    reader = camera.CameraReview(SimpleNamespace(), None, "")
    with pytest.raises(ValueError, match="measured"):
        reader.choose(route, measured + np.nan, pair)
    with pytest.raises(ValueError, match="rectified grayscale"):
        reader.choose(route, measured, pair[0])


def test_sample_generation_preserves_the_measurement_boundary(tmp_path, monkeypatch):
    from . import capture

    pair = np.arange(2 * 120 * 192, dtype="u1").reshape(2, 120, 192)
    measured = np.array([0.01, -0.01, 0.002])
    route = camera.Route(2.98, 0.1, -0.16)
    request = SimpleNamespace(route=route, private_fixture=object())

    def course(seed, part, i):
        assert (seed, part, i) == (771941, "combined", 225)
        return request, None

    monkeypatch.setattr(capture.drive.previous.S, "course", course)
    monkeypatch.setattr(
        capture.drive.previous.stereo, "parked", lambda c, opt: (measured, pair)
    )
    path = tmp_path / "measurement.npz"
    path.write_bytes(capture.sample("devA/225"))
    actual, origin, pixels = camera.read(path)
    assert actual == route
    np.testing.assert_array_equal(origin, measured)
    np.testing.assert_array_equal(pixels, pair)
    assert capture.resolve("A/225") == ("combined", 983077, 225)
    with pytest.raises(ValueError, match="index"):
        capture.resolve("devA/256")
    with pytest.raises(ValueError, match="index"):
        capture.resolve("B/-1")
    with pytest.raises(ValueError, match="unknown road"):
        capture.resolve("archived/1")
