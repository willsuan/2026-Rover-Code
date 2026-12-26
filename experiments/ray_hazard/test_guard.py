"""Geometry, support and calibration contracts for synthetic small obstacles."""

from types import SimpleNamespace

import numpy as np
import pytest
from active_grasp import bundles
from grasp_revisit import trial as T

from . import data, example, models as M, observe as O, score, veto


def test_projection_into_same_optics_recovers_pixels():
    item = data.fixture("fit", 0, True)
    view = SimpleNamespace(
        image=SimpleNamespace(focal=T.scene.F),
        rig=T.scene.calibration(item.seed, item.style, look=T.head_data.LOOKS[0]),
    )
    for h in O.PLANES:
        assert np.array_equal(O.correspondence(view, view, h), np.arange(160**2))
    with pytest.raises(ValueError):
        O.correspondence(view, view, 0.26)


def test_inter_camera_projections_do_not_invent_support():
    item = data.fixture("fit", 1, True)
    views = [
        SimpleNamespace(
            image=SimpleNamespace(focal=T.scene.F),
            rig=T.scene.calibration(item.seed, item.style, look=look),
        )
        for look in T.head_data.LOOKS
    ]
    ground = O.correspondence(*views, 0.0)
    high = O.correspondence(*views, 0.032)
    assert (ground == 160**2).any() and (ground != high).any()
    eyes = []
    for i in range(2):
        n = 160**2
        values = np.ones((n + 1, O.CHANNELS), np.float32)
        values[-1] = 0
        eyes.append(
            O.Camera(
                None,
                np.ones((160, 160), bool),
                {},
                values,
                tuple(O.correspondence(views[i], views[1 - i], h) for h in O.PLANES),
            )
        )
    obs = O.Pair(tuple(eyes))
    x = obs.features(0, np.flatnonzero(ground == 160**2))
    assert (x[:, : O.CHANNELS] == 1).all()
    assert (x[:, O.CHANNELS : 2 * O.CHANNELS] == 0).all()


def test_display_retains_missing_rays_and_labels_pixels_in_column_row_order():
    heights = np.full((160, 160), np.nan)
    heights[6, 40] = 4
    colors = example.heat(heights)
    assert np.array_equal(colors[6, 40], example.COLORS[2])
    assert np.array_equal(colors[40, 6], example.MISSING)
    assert example.region(np.isfinite(heights)) == [28, 0, 25, 25]
    assert example.region(np.zeros_like(heights, bool)) is None


def test_held_out_appearance_cannot_change_the_range_inputs():
    item = data.fixture("fit", 0, True)
    (a, b), original, _ = data.capture(item, 9, bundles.load().model)
    for i, eye in enumerate(a.eyes):
        active = np.flatnonzero(eye.keep)
        baseline = a.features(i, active)
        altered = b.features(i, active)
        assert baseline.shape == (len(active), O.WIDTH)
        assert np.array_equal(
            baseline[:, O.columns("range")], altered[:, O.columns("range")]
        )
        assert not np.array_equal(baseline, altered)
        with pytest.raises(ValueError, match="unmeasured"):
            a.features(i, np.flatnonzero(~eye.keep))
        truth, masks = data.targets(item, a, original, i)
        samples = data.indices(eye.keep, truth, masks, np.random.default_rng(4))
        assert samples.shape == (2, data.SAMPLES)
        assert eye.keep.ravel()[samples].all()


def test_raw_readout_is_bounded_and_respects_ablation_columns():
    rng = np.random.default_rng(3)
    x = rng.normal(size=(60, O.WIDTH)).astype(np.float32)
    for k in O.MODELS:
        columns = O.columns(k)
        shapes = ((36, len(columns)), (36,), (20, 36), (20,), (2, 20), (2,))
        weights = tuple((rng.normal(size=s) * 0.1).astype(np.float32) for s in shapes)
        model = M.Readout(k, weights)
        other = x + 3.0
        other[:, columns] = x[:, columns]
        first, z = model(x)
        second, y = model(other)
        assert np.array_equal(first, second) and np.array_equal(z, y)
        assert np.max(abs(first - O.SCALE * x[:, 1])) <= M.LIMIT_MM + 1e-5
    with pytest.raises(ValueError):
        M.Readout("paired", weights[1:])


def test_split_and_sampling_assertions():
    seen = set()
    for pilot in (True, False):
        for k, n in data.SIZES.items():
            samples = [data.fixture(k, i, pilot) for i in range(6 if pilot else n)]
            if k == "large":
                assert all(type(v) is T.Scene for v in samples)
            starts = {v.seed for v in samples}
            assert not starts & seen
            seen.update(starts)
    assert len(seen) == 30 + sum(data.SIZES.values())
    with pytest.raises(ValueError, match="optimizer partition"):
        data.training("small", None, False)


def test_distinct_operating_points_and_masked_blocks():
    x = np.arange(1000)
    assert score.order_statistic(x) == 990
    with pytest.raises(ValueError):
        score.order_statistic(x[:62])
    records = [dict(scores=dict.fromkeys(veto.METHODS, i)) for i in range(99)]
    records.append(dict(scores=None))
    gate = veto.levels(records, False)
    assert (gate["n"], gate["eligible"], gate["rank"]) == (99, 100, 95)
    assert gate["limits"]["paired"] == 94


def test_veto_does_not_change_five_frame_or_previously_held_pickups():
    def row(proposed, n, hit):
        base = dict.fromkeys(veto.EVENTS, False)
        base.update(
            proposed=proposed,
            mechanical=proposed,
            frames=n,
            unintended_contact=hit,
            verified=proposed and not hit,
        )
        return dict(scene=dict(seed=42), outcomes={"nominal.placed": base})

    rows = [
        row(True, 5, False),
        row(False, 9, False),
        row(True, 9, True),
        row(True, 9, False),
    ]
    measured = [
        {},
        {},
        {"nominal": dict(scores=dict(paired=0.9))},
        {"nominal": dict(scores=None)},
    ]
    report = veto.summarize(rows, measured, "nominal", dict(paired=0.5))
    assert report["n"] == 4 and report["eligible"] == 2
    assert report["insufficient"] == 1
    assert report["methods"]["placed"]["verified"] == 2
    assert report["methods"]["paired"]["verified"] == 1
    assert report["methods"]["paired"]["holds"] == 3
    assert report["methods"]["paired"]["stopped_incidents"] == [42]
    with pytest.raises(ValueError):
        veto.summarize(rows, [{}] * 4, "nominal", dict(paired=0.5))
