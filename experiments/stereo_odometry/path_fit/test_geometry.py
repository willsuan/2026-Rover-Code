"""Tests on generated motion with no recorded camera files or position data."""

from copy import deepcopy

import cv2
import numpy as np
import pytest

from ..trails import measure
from . import fit, geometry, model


def rows(n=480, gap=None):
    output = []
    for i in range(n):
        good = i > 0 and i != gap
        delta = np.eye(4)
        turn = [
            0.003 * np.cos(i / 21),
            0.007 + 0.002 * np.sin(i / 43),
            0.002 * np.sin(i / 37),
        ]
        delta[:3, :3] = cv2.Rodrigues(np.array(turn))[0]
        delta[:3, 3] = [
            0.04 * np.sin(i / 13),
            0.01 * np.cos(i / 75),
            0.31 + 0.04 * np.sin(i / 17),
        ]
        output.append(
            dict(
                accepted=good,
                tracks=160,
                supported=86 + i % 30,
                landmarks=120,
                long=60 - i % 30,
                transform=delta.tolist() if good else None,
            )
        )
    return output


def reference(data):
    return measure.Chain.from_rows(data).xyz


def test_correction_uses_only_this_increment_and_preserves_missing_data():
    data = rows(8, gap=4)
    original = deepcopy(data)
    for family in model.WIDTH:
        fitted = model.Correction(family, 1.0, (0.0,) * model.width(family))
        assert model.apply(fitted, data) == original
        if family not in model.FAMILIES:
            continue
        nonzero = model.Correction(family, 0.995, (2.0,) * model.width(family))
        changed = model.apply(nonzero, data)
        assert changed[0] == data[0] and changed[4] == data[4]
        assert changed[:5] == model.apply(nonzero, data[:5])
        assert changed[-1] == model.apply(nonzero, [data[-1]])[0]
        step = np.asarray(data[3]["transform"])
        adjusted = np.asarray(changed[3]["transform"])
        length = np.linalg.norm(step[:3, 3])
        assert abs(np.linalg.norm(adjusted[:3, 3]) / length - 0.995) <= 0.010001
        np.testing.assert_allclose(
            adjusted[:3, :3].T @ adjusted[:3, :3], np.eye(3), atol=1e-12
        )
        change = np.linalg.norm(
            model.log_rotation((adjusted[:3, :3] @ step[:3, :3].T)[None])
        )
        limit = 0.0005 * length + 0.0025 * np.linalg.norm(
            model.log_rotation(step[:3, :3][None])
        )
        assert change <= np.sqrt(3) * limit + 1e-12
    assert data == original


def test_malformed_motion_or_support_aborts():
    with pytest.raises(ValueError, match="correction"):
        model.Correction("joint", 1.0, (0.0,))
    with pytest.raises(ValueError, match="correction"):
        model.Correction("factory", 0.999)
    with pytest.raises(ValueError, match="correction"):
        model.Correction("scalar", float("nan"))
    with pytest.raises(ValueError, match="domain"):
        model.rotations(np.array([[0.2, 0.0, 0.0]]))
    identity = model.Correction("factory", 1.0)
    for key, value in (
        ("tracks", 4),
        ("landmarks", 0),
        ("supported", -2),
        ("long", 0.5),
        ("accepted", False),
        ("transform", np.full((4, 4), np.nan)),
        ("transform", np.diag([1, 1, -1, 1])),
        ("transform", np.eye(3)),
    ):
        sample = rows(2)[1]
        sample[key] = value
        with pytest.raises(ValueError):
            model.apply(identity, [sample])


def test_batched_training_equals_incremental_updates_at_breaks():
    data = rows(86, gap=38)
    rng = np.random.default_rng(1987)
    state = geometry.Stream.camera(data)
    for family in model.FAMILIES:
        w = rng.normal(size=model.width(family))
        design = model.design(family, state.delta, state.counts)
        corrected, g = state.integrate(design, 0.996, w, derivatives=True)
        online = model.Correction(family, 0.996, tuple(w.tolist()))
        expected = reference(model.apply(online, data))
        np.testing.assert_allclose(corrected, expected, atol=1e-12, rtol=0)
        np.testing.assert_array_equal(g[38], 0)
        second = geometry.Stream.camera(data[38:])
        new_design = model.design(family, second.delta, second.counts)
        sub, j = second.integrate(new_design, 0.996, w, derivatives=True)
        np.testing.assert_allclose(corrected[38:], sub, atol=1e-12, rtol=0)
        np.testing.assert_allclose(g[38:], j, atol=1e-12, rtol=0)


def test_analytic_trajectory_derivatives_for_every_joint_coefficient():
    data = rows(120, gap=78)
    stream = geometry.Stream.camera(data)
    signals = model.design("joint", stream.delta, stream.counts)
    w = np.random.default_rng(141).normal(size=model.width("joint"))
    _, jac = stream.integrate(signals, 0.994, w, derivatives=True)
    h = 1e-4
    for i, axis in enumerate(np.eye(len(w))):
        a = stream.integrate(signals, 0.994, w + h * axis, derivatives=False)[0]
        b = stream.integrate(signals, 0.994, w - h * axis, derivatives=False)[0]
        np.testing.assert_allclose(
            jac[:, :, i], (a - b) / (2 * h), atol=2e-8, rtol=1e-5
        )


def test_survey_targets_do_not_cross_breaks_and_ignore_coordinate_rotation():
    data = rows(gap=222)
    path = reference(data)
    chain = measure.Chain.from_rows(data)
    lengths, turns = geometry.targets(path, chain)
    for target in [*lengths, *turns]:
        start = target.first[0]
        end = (target.second or target.first)[1]
        assert np.array_equal(chain.segments[start], chain.segments[end])
        rotated = path.copy()
        rotated[222:] = path[222:] @ cv2.Rodrigues(np.array([0.4, 0.2, -1.0]))[0] + [
            9,
            -8,
            36,
        ]
        np.testing.assert_allclose(target.error(rotated, None)[0], 0, atol=1e-10)
    with pytest.raises(ValueError, match="calibration windows"):
        geometry.Route.observed(data[:3], path[:3])
    with pytest.raises(ValueError, match="measurable"):
        geometry.Route.observed(data[:50], path[:50])


def test_robust_loss_gradient_and_optimizer_on_known_distortion():
    data = rows()
    true = model.Correction("drift", 0.995, (0.3, -1.2, 0.2))
    survey = reference(model.apply(true, data))
    route = geometry.Route.observed(data, survey)
    problem = fit.Problem.create("joint", [route])
    rng = np.random.default_rng(54)
    w = rng.normal(size=model.width("joint"))
    value, gradient, hessian = problem.objective(w, 0.03, derivatives=True)
    assert value > 0
    assert np.linalg.eigvalsh(hessian).min() > 0.02999
    for direction in rng.normal(size=(6, len(w))):
        h = 1e-5
        a = problem.objective(w + h * direction, 0.03)[0]
        b = problem.objective(w - h * direction, 0.03)[0]
        assert gradient @ direction == pytest.approx((a - b) / (2 * h), abs=2e-6)
    corrected, trace = fit.train([route], "drift", 0.003)
    assert np.all(np.diff(trace["loss"]) < 0)
    assert corrected.weights[1] < 0
    angular = fit.Problem.create("drift", [route])
    assert (
        angular.objective(corrected.weights)[0]
        < 0.2 * angular.objective(np.zeros(3))[0]
    )


def test_fold_fit_and_survey_cannot_use_a_different_section():
    data = rows(200)
    route = geometry.Route.observed(data, reference(data))
    with pytest.raises(ValueError, match="development"):
        fit.compare({8: route, 21: route, 12: route})
    scores = []
    for family in model.WIDTH:
        for strength in fit.STRENGTHS if family in model.FAMILIES else (0.0,):
            loss = 0.7 if family in model.ANGULAR else 1.0
            folds = {str(k): dict(validation=loss) for k in fit.TRAINING}
            scores.append(
                dict(family=family, strength=strength, folds=folds, mean=loss)
            )
    choice = fit.choose(scores)
    assert choice["primary"] == "drift" and choice["qualified"]
    assert choice["strengths"]["drift"] == 0.03
    with pytest.raises(ValueError, match="penalty"):
        fit.choose(scores[:-1])
