import numpy as np
import pytest
from terrain_forecast.preview import Preview, SHAPE
from trajectory_study.route import Route
from . import surface as s, choice as c

pytest.importorskip("cv2")


def fixture():
    a = np.zeros(SHAPE, "f4")
    a[1] = 1
    return Preview(a, (0.0, 0.0, -0.44), 1200, "")


def test_stationary_pose_rotation_and_mechanism_layout():
    h = s.chassis()
    assert h.shape == (12, 2) and not h.flags.writeable
    np.testing.assert_allclose(h[0], [0.452, 0.366])
    np.testing.assert_allclose(h[-1], [-0.473, -0.465])
    path = np.array([[[1.0, 2.0, np.pi / 2], [1.0, 3.0, np.pi / 2]]])
    x, y = s.footprint(path, path[0, 0])
    np.testing.assert_allclose(x[0, 1], 1 + h[:, 0])
    np.testing.assert_allclose(y[0, 1], h[:, 1])


def test_neighbors_suppress_isolated_speckle_and_low_support():
    a = fixture()
    a.field[0, 20, 14] = 0.14
    assert not s.survey(a).raised.any()
    a.field[0, 10:18, 15:20] = 0.12
    seen = s.survey(a)
    assert seen.raised.sum() == 40 and seen.distance.min() == 0.0
    a.field[1, 10:18, 15:20] = 0.1
    assert not s.survey(a).raised.any()


def test_known_patch_triggers_shift_and_missing_evidence_holds():
    a = fixture()
    r = Route(3.0, 0.0, 0.0)
    pose = np.zeros(3)
    keep = c.resolve("detour", r, pose, a)
    assert keep.command is r and not keep.changed
    a.field[0, 30:36, 12:18] = 0.13
    blocked = c.resolve("veto", r, pose, a)
    assert blocked.held and blocked.reason == "no_clear_option"
    shift = c.resolve("detour", r, pose, a)
    assert shift.changed and not shift.held
    assert shift.original_gap < 0 and shift.chosen_gap >= 0.08
    assert shift.demand <= 0.86 * 6.2
    a.field[1] = 0
    lost = c.resolve("detour", r, pose, a)
    assert lost.held and lost.reason == "insufficient_forward_support"


def test_impenetrable_scene_has_no_selected_knots():
    a = fixture()
    a.field[0, :, 10:18] = 0.13
    move = c.resolve("detour", Route(2.8, 0.02, 0.05), np.zeros(3), a)
    assert move.held and move.knots is None and move.support is None
    assert move.eligible == 0
    with pytest.raises(ValueError):
        c.Settings(reserve=0.001)
    with pytest.raises(ValueError):
        c.Settings(threshold=float("nan"))
