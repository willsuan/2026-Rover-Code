from dataclasses import replace
import numpy as np
import pytest

from terrain_forecast.preview import Preview, SHAPE
from trajectory_study.route import Route
from . import choice as q, paths as p, surface as s

pytest.importorskip("cv2")


def survey():
    x = np.zeros(SHAPE, "f4")
    x[1] = 1.0
    x[0, 30:37, 10:16] = 0.12
    return Preview(x, (0.0, 0.0, -0.4), 1_000, "")


def test_subsequence_lower_bound_never_rejects_an_available_course():
    rng = np.random.default_rng(39287)
    for _ in range(6):
        route = Route(
            rng.uniform(2.4, 3.3), rng.uniform(-0.5, 0.5), rng.uniform(-0.25, 0.25)
        )
        budget = rng.uniform(4.3, 6.1)
        full = p.geometry(route)
        short = p.geometry(route, stride=8)
        assert np.all(short.demand <= full.demand + 1e-12)
        limited = p.attainable(route, budget)
        np.testing.assert_array_equal(
            limited.controls[limited.demand <= budget],
            full.controls[full.demand <= budget],
        )
        np.testing.assert_array_equal(limited.controls[0], np.zeros(3))
        with pytest.raises(ValueError):
            p.schedule(short, 0)
    with pytest.raises(ValueError):
        p.geometry(route, stride=5)


def test_refinement_keeps_original_and_strict_veto_semantics():
    cfg = q.Settings(tire="tread", levels=2, reward=6.0, check_first=True)
    r = Route(2.88, 0.0, 0.01)
    pose = np.zeros(3)
    z = survey()
    empty = replace(z, field=z.field.copy())
    empty.field[0] = 0.0
    result = q.resolve("detour", r, pose, empty, cfg)
    assert result.command is r and result.candidates == 1
    forbidden = q.resolve("veto", r, pose, z, cfg)
    assert forbidden.held and forbidden.candidates == 1
    a = q.resolve("detour", r, pose, z, cfg)
    b = q.resolve("detour", r, pose, z, replace(cfg, levels=0))
    assert a.changed and not a.held and a.candidates > b.candidates
    assert (
        a.chosen_gap >= cfg.reserve and a.demand <= (72 - cfg.taper) * 0.1 * cfg.speed
    )
    assert a.support >= cfg.min_support
    assert max(abs(np.array(a.knots))) <= 0.72
    for bad in (
        dict(levels=True),
        dict(reward=np.nan),
        dict(tire="oracle"),
        dict(native="cpu"),
        dict(check_first=1),
    ):
        with pytest.raises(ValueError):
            replace(cfg, **bad)


def test_refinement_grid_no_duplicates():
    z = np.array([[0.0, 0.0, 0.0], [0.09, 0.0, 0.0]])
    a = np.array([1.0, 1.0])
    rows = q.Pool(z, a, a, a, a)
    proposed = q.neighbors(rows, q.Settings(), 5.0, 1)
    both = np.r_[z, proposed]
    assert len(both) == len(np.unique(both, axis=0))
    assert len(proposed) > 10
    np.testing.assert_allclose(proposed / 0.045, np.rint(proposed / 0.045))


def test_edge_offsets_can_hit_a_ledge_without_moving_the_center():
    sample = np.zeros((1, 1, 3))
    sample[0, 0, 0] = 0.75
    z = survey()
    z.field[0] = 0.0
    obstacle = np.zeros(SHAPE[1:], bool)
    obstacle[33, 16] = True
    seen = s.survey(z, contour=obstacle)
    a = s.sweep(seen, sample, np.zeros(3))
    b = s.sweep(seen, sample, np.zeros(3), tire="tread")
    assert b.tire[0] < a.tire[0] - 0.06
    np.testing.assert_array_equal(a.exposure, b.exposure)
    np.testing.assert_array_equal(a.link, b.link)
    with pytest.raises(ValueError):
        s.sweep(seen, sample, np.zeros(3), tire="bad")


def test_native_sweep_on_random_transforms_and_boundaries():
    native = pytest.importorskip("_corridor_sweep")
    rng = np.random.default_rng(8131)
    view = survey()
    view.field[1] = rng.uniform(size=view.field[1].shape)
    seen = s.survey(view)
    path = rng.uniform([-3.0, -4.0, -3.0], [6.0, 4.0, 3.0], (63, 97, 3))
    pose = np.array([0.15, 0.002, -0.17])
    for tire in ("hub", "round", "mixed", "tread"):
        a = s.sweep(seen, path, pose, tire=tire)
        b = s.sweep(seen, path, pose, tire=tire, native=True)
        np.testing.assert_array_equal(a.exposure, b.exposure)
        for key in ("link", "tire", "pressure"):
            np.testing.assert_allclose(getattr(a, key), getattr(b, key), atol=5e-7)
        path = p.geometry(Route(2.88, 0.0, 0.01), rng.normal(size=(61, 3)) * 0.1).path
    axes = np.ones((17, 97, 4))
    for arr in (axes, axes[:, :, :3], axes.astype("f4"), axes[::-1]):
        with pytest.raises((ValueError, TypeError)):
            native.sweep(arr, s.chassis(), seen.distance, seen.support, False)
    bad = seen.support.copy()
    bad[0, 1] = np.nan
    with pytest.raises(ValueError):
        native.sweep(axes, s.chassis(), seen.distance, bad, False)
    raw = np.empty(8 * axes.size + 1, "u1")
    misaligned = raw[1:].view("f8").reshape(axes.shape)
    with pytest.raises(ValueError, match="unaligned"):
        native.sweep(misaligned, s.chassis(), seen.distance, seen.support, False)
