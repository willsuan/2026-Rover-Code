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
