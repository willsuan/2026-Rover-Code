from copy import deepcopy

import cv2 as cv
import numpy as np
import pytest

from grip_depth.pair_review import geometry
from release_render.check import nearest_box
from release_reference import rays
from table_witness import fixture as bench
from table_witness.measure import Change

from . import source as G, evidence as E, rank as R, train


def raster(eyes, count, center):
    rng = np.random.default_rng(3952)
    obs = []
    for eye in eyes:
        _, _, f, rig = geometry(eye)
        u = (np.arange(160) - 79.5) / f
        x, y = np.meshgrid(u, u)
        ray = np.stack((x, y, np.ones_like(x)), axis=2) @ rig.rotation
        origin = -rig.rotation.T @ rig.translation
        table = -origin[2] / ray[..., 2]
        box = (0.019 - origin[2]) / ray[..., 2]
        xy = origin[:2] + ray[..., :2] * box[..., None]
        visible = (np.abs(xy - center) < [0.015, 0.012]).all(axis=2)
        depth = np.where(visible, box, table)
        obs.append(depth + rng.normal(0, 0.00012, (count, 160, 160)))
    return np.asarray(obs, np.float32)


def twins():
    eyes = bench.surveyed()
    offset = Change((3.0, -9.0))
    moved = [bench.shift(c, offset) for c in eyes]
    site = [0.027, 0.015]
    before = E.clouds(eyes, raster(eyes, 9, site), 9)
    fixed = E.clouds(eyes, raster(eyes, 5, site), 5)
    changed = E.clouds(eyes, raster(moved, 5, site), 5)
    return dict(
        fixed=E.describe(before, fixed, offset),
        moved=E.describe(before, changed, offset),
    )


def test_splits_are_disjoint():
    seeds = {
        G.scene(part, i, pilot).seed
        for pilot, sizes in ((True, G.PILOT_SIZES), (False, G.SIZES))
        for part, n in sizes.items()
        for i in range(n)
    }
    assert len(seeds) == sum(G.PILOT_SIZES.values()) + sum(G.SIZES.values())
    assert min(seeds) > G.S.PILOT + 3000
    assert G.SIZES["negative"] == 72


def test_raised_static_feature_selects_the_observed_mapping():
    row = twins()
    for key in ("fixed", "moved"):
        assert row[key]["reason"] == "ok"
    models = R.fit([row], [row])
    for name, m in models.items():
        assert R.assess(row["fixed"], m)["reason"] == "supports_identity"
        assert R.assess(row["moved"], m)["reason"] == "supports_correction"
        assert np.all(R.weights(m["weights"]) >= 0)


def test_swapping_the_hypotheses_reverses_score_and_preserves_margin():
    row = twins()
    models = R.fit([row], [row])
    a = row["fixed"]
    b = dict(a, candidate=a["identity"], identity=a["candidate"])
    for m in models.values():
        assert R.assess(b, m)["score"] == -R.assess(a, m)["score"]


def test_receiving_tool_and_missing_depth_provide_no_stationary_support():
    eyes = bench.surveyed()
    z = raster(eyes, 5, [-0.01, -0.209])
    assert all(c.reason == "sparse" for c in E.clouds(eyes, z, 5))
    z[0] = np.nan
    assert E.clouds(eyes, z, 5)[0].reason == "missing_depth"


@pytest.mark.parametrize("key", ("eye", "frames", "infinity", "bad_depth", "type"))
def test_invalid_input_cannot_create_support(key):
    eyes = bench.surveyed()
    z = raster(eyes, 9, [0.0, 0.04])
    if key == "eye":
        eyes[0] = eyes[1]
    elif key == "frames":
        z[0, 1] = z[0, 2]
    elif key == "infinity":
        z[1, 2, 0, 0] = np.inf
    elif key == "bad_depth":
        z[1, 2, 0, 0] = -1.0
    else:
        z = z.astype(np.float64)
    with pytest.raises(ValueError):
        E.clouds(eyes, z, 9)


def test_absence_and_ambiguity_have_explicit_cost():
    row = twins()
    models = R.fit([row], [row])
    accepted = dict(reason="accepted", state="confirmed", frame=0, radius_mm=1.8)
    initial = dict(independent=accepted, history=accepted)
    for evidence in (
        dict(reason="missing_history", correction_mm=4.0),
        dict(row["fixed"], candidate=row["fixed"]["identity"]),
        dict(
            row["fixed"],
            candidate=[0.01] * len(E.NAMES),
            identity=[0.01] * len(E.NAMES),
        ),
    ):
        result = R.decide(initial, evidence, models)["methods"]
        assert result["learned"] == accepted
        assert result["strict_learned"]["state"] == "withheld"
    held = dict(state="withheld", reason="prior")
    result = R.decide(dict(independent=accepted, history=held), None, models)["methods"]
    assert result["independent"] == accepted
    assert all(result[k] == held for k in R.METHODS[1:])
    tiny = R.decide(initial, dict(correction_mm=0.3), models)["methods"]
    assert set(tiny) == set(R.METHODS) and all(v == accepted for v in tiny.values())


def test_invalid_training_or_vote_model_fails():
    row = twins()
    inconsistent = dict(row, moved=None)
    with pytest.raises(ValueError):
        train.vector(inconsistent)
    with pytest.raises(ValueError):
        R.learn([dict(fixed=None, moved=None)])
    model = R.fit([row], [row])
    broken = deepcopy(model["learned"])
    broken["weights"][0] = -1
    with pytest.raises(ValueError):
        R.assess(row["moved"], broken)


def test_sensor_intervention_moves_only_obstacle_geometry():
    cv.setNumThreads(1)
    readers = G.O.E.Readers.load()
    for i in range(G.PILOT_SIZES["matched"]):
        item = G.scene("matched", i, True)
        if not item.obstacles():
            continue
        _, choice, views = G.O.approach(item, readers)
        if not choice:
            continue
        run, _ = G.F.launch(item, choice)
        obs = G.prior.follow(run, item.seed)
        if len(obs.window) == 5:
            break
    else:
        pytest.fail("no observed pilot obstacle")
    original = obs.window[-1][1]
    positions = original.geom_xpos.copy()
    rotations = original.geom_xmat.copy()
    window, ids = G.shifted_barriers(run.sim, obs.window, G.F.LARGE)
    current = window[-1][1]
    assert ids and np.array_equal(original.geom_xpos, positions)
    assert np.array_equal(original.geom_xmat, rotations)
    changed = np.flatnonzero((current.geom_xpos != positions).any(axis=1))
    assert list(changed) == ids
    assert np.array_equal(original.qpos, current.qpos)
    count = 0
    model = run.sim.model
    for c in views[0]["cameras"]:
        origin, direction, _ = G.O.I.rays(c)
        unit = direction.reshape(-1, 3)
        nearest = nearest_box(model, current, origin, unit)
        d, labels = rays.cast(model, current, origin, unit)
        visible = np.isin(labels, ids)
        np.testing.assert_allclose(d[visible], nearest[visible], rtol=0, atol=1e-8)
        _, before = rays.cast(model, original, origin, unit)
        count += int((visible != np.isin(before, ids)).sum())
    assert count > 0


def test_table_edges_are_out_of_view_and_landmark_alias_is_metric():
    from . import field

    result = field.geometry_audit()
    for eye in result["eyes"]:
        assert eye["minimum_margin_mm"] > 0
        for v in eye["projections"]:
            assert v["maximum_pixel"] < 1e-8
            assert v["maximum_axial_mm"] < 1e-8


def test_rejected_components_do_not_supply_missing_support():
    mask = np.zeros((12, 8), bool)
    mask[:3, 1:4] = True
    mask[5:8, 1:4] = True
    mask[2:4, 7] = True
    xyz = np.zeros((mask.sum(), 3))
    xyz[0, 1] = -135.0
    rejected = E.receiver_connected(mask, xyz)
    # Two rows of dropout separate the visible regions. A single dilation
    # connects them. Only the original measured points are ever selected.
    assert np.array_equal(rejected, np.nonzero(mask)[1] < 7)


def test_crop_ablation_switches_only_the_post_release_exclusion():
    row = twins()
    models = R.fit([row], [row])
    accepted = dict(reason="accepted", state="outside", frame=0, radius_mm=1.8)
    reference = dict(independent=accepted, history=accepted)
    evidence = dict(row["fixed"], crop=row["moved"])
    opinions = R.decide(reference, evidence, models)
    assert opinions["methods"]["learned"]["state"] == "withheld"
    assert opinions["methods"]["crop_learned"] == accepted
    assert opinions["gates"]["crop_geometry"] == R.assess(
        row["moved"], models["geometry"]
    )
