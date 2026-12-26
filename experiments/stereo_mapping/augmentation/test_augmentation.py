"""Check the matched design with small fixtures and no recordings."""

from dataclasses import replace

import numpy as np
import pytest

from stereo_quality.data import Images, Stereo
from .. import memory, quarry, rays, synthetic
from ..test_filter import models
from ..test_geometry import plane
from ..test_quality import reliability
from . import (
    ARMS,
    DEV,
    ENVIRONMENTS,
    LENGTH,
    TEST,
    TRAIN,
    compare,
    fit,
    inference,
    scenes,
)


def bundle():
    model = inference.Model(models()["temporal"], reliability())
    return dict.fromkeys(ARMS, model)


def test_split_and_matched_support_before_labels():
    sites = (
        TRAIN
        + DEV
        + TEST
        + synthetic.TRAIN
        + synthetic.DEV
        + synthetic.TEST
        + (quarry.DEMO,)
    )
    assert len(set(sites)) == len(sites)
    with pytest.raises(ValueError, match="training terrain"):
        fit.donors(TEST[0])
    with pytest.raises(ValueError, match="evaluation terrain"):
        compare.held(DEV[0], {})
    pairs = [plane(i) for i in range(3)]
    observations = []
    for k, indices in enumerate(([1, 2, 4, 5], [2, 3, 5], [0, 2, 3, 5])):
        rows = np.full((len(indices), len(rays.INPUT)), k, np.float32)
        rows[:, 0] = indices
        observations.append(
            inference.Observed(None, rays.Rays(np.array(indices), rows), None)
        )
    truth = np.full(pairs[0].camera.shape, 12, np.float32)
    ids, data = fit.matched(observations, pairs, truth, np.random.default_rng(4))
    assert ids.tolist() == [2, 5]
    for i, arm in enumerate(ARMS):
        selected = fit.balanced(data, arm)
        assert selected.shape == (4, len(rays.INPUT) + 2)
        assert selected[:, 0].tolist() == [2, 5, 2, 5]
        assert selected[:, 1].tolist() == [0, 0, i, i]
        np.testing.assert_array_equal(selected[2:, -2], pairs[i].right.ravel()[ids])
        np.testing.assert_array_equal(selected[:, -1], 12)
    observations[2] = inference.Observed(None, None, "lost")
    assert fit.matched(observations, pairs, truth, np.random.default_rng(4)) == (
        None,
        None,
    )


def test_optical_registration_and_motion():
    camera = Stereo(160, 112, 128.0, 80.0, 56.0, 0.0, 0.125, 32)
    weather = scenes.Weather.draw(camera, quarry.DEMO, 0, True)
    right = np.eye(4)
    right[0, 3] = camera.baseline_m
    d = np.full(camera.shape, 2, np.float32)
    left_field = weather.fields(camera, np.eye(4), d, 0.0)
    right_field = weather.fields(camera, right, d, 0.0)
    np.testing.assert_allclose(
        left_field.gain[:, 2:], right_field.gain[:, :-2], atol=1e-6
    )
    moving = weather.fields(camera, np.eye(4), d, 1.1)
    assert np.mean(np.abs(moving.gain - left_field.gain)) > 0.02
    np.testing.assert_array_equal(left_field.transmission, moving.transmission)
    still = replace(weather, wind=0.0).fields(camera, np.eye(4), d, 1.1)
    np.testing.assert_array_equal(left_field.gain, still.gain)
    far = weather.fields(camera, np.eye(4), d / 2, 0.0)
    assert np.all(far.transmission < left_field.transmission)
    sky = weather.fields(camera, np.eye(4), d * 0, 0.0)
    np.testing.assert_array_equal(sky.gain, 1)


def test_disturbances_share_sensor_draws_and_blackout_affects_only_left():
    pair = plane()
    camera = pair.camera
    weather = scenes.Weather.draw(camera, quarry.DEMO, 0, True)
    d = np.full(camera.shape, 12, np.float32)
    layers = weather.fields(camera, np.eye(4), d, 0.0)

    def eye(image):
        return scenes.Eye(np.repeat(image[:, :, None], 3, axis=2), d, layers)

    frame = scenes.Frame(camera, weather, 0, np.eye(4), eye(pair.left), eye(pair.right))
    for environment in ENVIRONMENTS:
        a = frame.capture(environment)
        b = frame.capture(environment)
        assert np.array_equal(a.pair.left, b.pair.left)
        assert np.array_equal(a.pair.right, b.pair.right)
        uniform = frame.capture(environment, spatial=False)
        assert np.array_equal(uniform.color, a.color) == (
            environment in ("sensor", "clean")
        )
    missed = replace(frame, index=LENGTH // 2)
    for environment in ("sensor", "compound"):
        captured = missed.capture(environment)
        assert not captured.pair.left.any()
        assert not captured.color.any()
        assert captured.pair.right.any()
    assert missed.capture("clean").pair.left.any()
    with pytest.raises(ValueError, match="intervention"):
        frame.capture("unspecified")


def test_predict_before_scoring_and_after_black_frame():
    before, current = plane(), plane(3)
    history = memory.update(before, None)
    missing = Images(current.camera, np.zeros_like(current.left), current.right)
    heads = bundle()
    changed = Images(current.camera, current.left, np.zeros_like(current.right))
    f = inference.predict(history, current.left, heads, 1)
    repeated = inference.predict(history, changed.left, heads, 2)
    assert list(f.estimates) == ["global", "spatial", "repeat"]
    assert list(repeated.estimates) == ["spatial", "repeat", "global"]
    for arm in ARMS:
        np.testing.assert_array_equal(
            f.estimates[arm].image, repeated.estimates[arm].image
        )
        np.testing.assert_array_equal(
            f.estimates[arm].geometry.probability,
            repeated.estimates[arm].geometry.probability,
        )
    depth = np.full(current.camera.shape, 12, np.float32)
    depth[:30] = 0
    ok = compare.scores(f, before.right, current.right, depth)
    cart = compare.scores(f, before.right, changed.right, None)
    assert ok["arms"]["spatial"]["mae"] < cart["arms"]["spatial"]["mae"]
    assert "brier" not in cart["arms"]["global"]
    black, r, _ = compare.advance(history, missing, heads, 1, depth)
    recovered, s, _ = compare.advance(black, current, heads, 2, depth)
    for row in (r, s):
        assert row["status"] == "lost" and row["coverage"] == 0
        assert all(row["arms"][k]["mae"] == row["carry"] for k in ARMS)
    assert np.array_equal(recovered.pair.left, current.left)
    summary = compare.summarize([ok, r, s], depth.size)
    assert summary["refused"] == 2
    assert summary["arms"]["global"]["accepted"] == pytest.approx(ok["coverage"] / 3)
    assert 0 < summary["arms"]["global"]["failure"] < 1


def test_separate_adoption_requires_clean_guard_and_site_wins():
    sites = {
        seed: {
            env: dict(
                arms={
                    "repeat": dict(mae=1, brier=0.2),
                    "global": dict(mae=1, brier=0.2),
                    "spatial": dict(mae=1.03 if env == "clean" else 0.9, brier=0.19),
                }
            )
            for env in ENVIRONMENTS
        }
        for seed in TEST
    }
    result = compare.recommendation(sites)
    assert not result["mae"]["prefer_spatial"]
    assert result["brier"]["prefer_spatial"]
    for seed in TEST[:2]:
        for env in ENVIRONMENTS[1:]:
            sites[seed][env]["arms"]["spatial"]["brier"] = 0.201
    result = compare.recommendation(sites)
    assert result["brier"]["wins"] == 4
    assert not result["brier"]["prefer_spatial"]
    del sites[TEST[-1]]["haze"]["arms"]["spatial"]["brier"]
    invalid = compare.recommendation(sites)["brier"]
    assert invalid["missing"] == [[TEST[-1], "haze", "spatial"]]
    assert not invalid["prefer_spatial"]
    del sites[TEST[-1]]
    with pytest.raises(ValueError, match="grid"):
        compare.recommendation(sites)


def test_synchronized_demo_export(tmp_path):
    import cv2 as cv
    import json
    from . import preview

    def shot(i):
        pair = plane(i * 3)
        camera = pair.camera
        weather = scenes.Weather.draw(camera, quarry.DEMO, 0, True)
        d = np.full(camera.shape, 12, np.float32)
        layers = weather.fields(camera, np.eye(4), d, i * 0.2)

        def eye(image):
            return scenes.Eye(np.repeat(image[:, :, None], 3, axis=2), d, layers)

        return scenes.Frame(
            camera, weather, i, np.eye(4), eye(pair.left), eye(pair.right)
        )

    dest = tmp_path / "scene"
    preview.export(dest, [shot(0), shot(1)], bundle(), "fixture")
    manifest = json.loads((dest / "scene.json").read_bytes())
    first, second = manifest["frames"]
    assert manifest["seed"] == quarry.DEMO and manifest["kind"] == "procedural"
    assert set(first["conditions"]) == set(ENVIRONMENTS)
    assert set(second["conditions"]) == set(ENVIRONMENTS)

    def read(name):
        return cv.imread(str(dest / name), cv.IMREAD_UNCHANGED)

    np.testing.assert_array_equal(read(second["right_disparity"]), 12 * 256)
    clean = second["conditions"]["clean"]
    assert clean["status"] == "ok"
    assert set(clean["models"]) == set(ARMS)
    seen = read(clean["support"]) == 255
    assert seen.mean() == clean["stats"]["coverage"]
    for arm, item in clean["models"].items():
        np.testing.assert_array_equal(read(item["accepted"]) > 0, seen)
        forecast = read(item["pred"])
        old = read(first["conditions"]["clean"]["right"])
        np.testing.assert_array_equal(forecast[~seen], old[~seen])
    with pytest.raises(ValueError, match="time order"):
        preview.export(tmp_path / "wrong", [shot(1)])
