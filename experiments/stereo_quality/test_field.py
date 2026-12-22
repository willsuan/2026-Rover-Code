"""Cross-package tests for the optional stereo/terrain trial."""

import numpy as np
import pytest

pytest.importorskip("rover_replay")
pytest.importorskip("perception.post_observation")

from rover_replay.ground import Footprint
from rover_replay.ground_trial import scenario, cast
from rover_replay.records import Profile
from .field import rig, BASELINE, Housing, render, deck_mask
from .mounts import project, scenarios
from .policy import screen
from .terrain_eval import placements, compare
from .test_confidence import Fake


def test_full_strip_requires_more_than_a_visible_target():
    c = rig().camera
    g, p = scenarios()
    poses = np.array([[0.35, 1.15, 52.5], [0.05, 1.15, 6.5], [0.08, 0.76, 30.0]])
    visible = project(c, Housing(), g, poses) >= 4
    markers = project(c, Housing(), p, poses) >= 4
    assert list(visible.all(axis=1)) == [True, False, False]
    assert list(markers.all(axis=1)) == [False, True, False]
    assert markers[0].sum() == 6


def test_simulated_mask_uses_nominal_deck_only():
    m = rig()
    void = deck_mask(m)
    assert void.shape == (m.camera.height, m.camera.width)
    assert void[-1, m.camera.width // 2]
    assert not void[0].any()
    assert (void == deck_mask(m)).all()


@pytest.mark.parametrize("layout", ["low", "high"])
def test_surface_geometry_and_baseline(layout):
    m = placements()[layout]
    sc = scenario(24437, "flat")
    pair = render(m, sc, "granular")
    repeat = render(m, sc, "granular")
    np.testing.assert_array_equal(pair.right, repeat.right)
    assert pair.camera.baseline_m == BASELINE
    assert not np.array_equal(pair.left, pair.right)
    truth, _ = cast(m, sc)
    model = (Fake(0.85), {"thresholds": {"block": 0.5}})
    view = screen(pair, "block", model)
    mask = deck_mask(m)
    _, details = compare(pair, m, mask, "block", model, Profile.read())
    p, depth = details["filtered"]
    assert np.isnan(depth[mask]).all()
    np.testing.assert_array_equal(depth[~mask], view.axial_m[~mask])
    abs_z = np.abs(truth - depth)
    assert np.nanmedian(abs_z) < 0.02
    if layout == "low":
        assert p.forward(Footprint()) == 0.0
    else:
        assert p.forward(Footprint()) > 1.4


def test_disabled_camera_not_credited():
    m = placements()["high"]
    images = render(m, scenario(690, "blank"), "dim")
    model = (Fake(0.50), {"thresholds": {"block": 0.7}})
    item, _ = compare(images, m, deck_mask(m), "block", model, Profile.read())
    assert item["filtered"]["accepted"] == 0
    assert item["filtered"]["forward"] == 0
