"""Scale belongs only to a distinct, sufficiently sampled reference plane."""

from __future__ import annotations

import cv2 as cv
import numpy as np
import pytest

from perception.post_observation import Rejected
from perception.scale_card import card_width
from rover_replay.site.fixture import landscape
from rover_replay.site.quality import VIEWS


def marker(n, idx):
    d = cv.aruco.getPredefinedDictionary(cv.aruco.DICT_4X4_50)
    if hasattr(cv.aruco, "generateImageMarker"):
        return cv.aruco.generateImageMarker(d, idx, n)
    return cv.aruco.drawMarker(d, idx, n)


@pytest.mark.parametrize("seed", [921, 971, 2001])
@pytest.mark.parametrize("role", VIEWS)
def test_terrain_card_size(seed, role):
    gray = cv.cvtColor(landscape(seed, role, "none"), cv.COLOR_BGR2GRAY)
    assert card_width(gray, 31) == pytest.approx(
        72 if role == "detail" else 42, abs=0.45
    )


@pytest.mark.parametrize("ids", [(), (31, 31), (31, 21), (21,)])
def test_ambiguous_card(ids):
    image = np.full((257, 450), 223, np.uint8)
    for j, idx in enumerate(ids):
        x = 40 + 180 * j
        image[20:96, x : x + 76] = marker(76, idx)
    with pytest.raises(Rejected, match="missing_scale"):
        card_width(image, 31)


def test_short_card():
    image = np.full((157, 250), 223, np.uint8)
    image[20:38, 20:38] = marker(18, 31)
    with pytest.raises(Rejected):
        card_width(image, 31)


def test_wrong_format():
    with pytest.raises(ValueError):
        card_width(np.zeros((80, 80, 3), np.uint8), 1)
