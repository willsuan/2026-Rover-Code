from dataclasses import replace
import numpy as np
import pytest

from . import distribution as d, predictor, study
from .test_dynamics import inputs


def example():
    shapes = (2, 7, 4, 2)
    y = np.zeros((*shapes, 5))
    y[..., 1, 0] = 0.2
    p = np.zeros(shapes)
    p[..., 0], p[..., 1] = 0.35, 0.65
    scales = np.full(shapes, 0.03)
    return d.Mixture(np.full((2, 7, 5), 0.2), p, y, scales)


def test_radial_normalization_and_mixture_weights():
    m = example()
    actual = np.zeros((2, 7, 4, 5))
    # At zero, one component is centered, the other is displaced by 20 cm.
    ref = (0.35 + 0.65 * np.exp(-0.2 / 0.03)) / (2 * np.pi * 0.03**2)
    np.testing.assert_allclose(m.location_loss(actual), -np.log(ref))
    np.testing.assert_allclose(m.forecast().state[..., 0], 0.65 * 0.2)
    spread = 6 * 0.03**2 + 0.35 * 0.13**2 + 0.65 * 0.07**2
    np.testing.assert_allclose(m.forecast().scale, np.sqrt(spread))
    np.testing.assert_allclose(m.event_loss(np.full((2, 7), 4)), np.log(5))
    np.testing.assert_allclose(d.average([m, m, m]).location_loss(actual), -np.log(ref))
    # Integral in polar coordinates. Roundoff near radius zero dominates.
    r = np.linspace(0.0, 2.0, 20001)
    radial = 2 * np.pi * r * np.exp(-r / 0.03) / (2 * np.pi * 0.03**2)
    assert np.trapz(radial, r) == pytest.approx(1.0, abs=2e-6)
    assert np.trapz(r**2 * radial, r) == pytest.approx(6 * 0.03**2, abs=1e-8)


def test_zero_probability_components_do_not_appear_in_scores():
    m = example()
    m.probability[..., 0] = 1
    m.probability[..., 1] = 0
    target = np.zeros((2, 7, 4, 5))
    original = m.location_loss(target)
    m.locations[..., 1, :] = 50
    np.testing.assert_array_equal(original, m.location_loss(target))
    target.fill(10)
    assert np.isfinite(m.location_loss(target)).all()
    m.probability[..., 0] = 0.999
    with pytest.raises(ValueError):
        m.forecast()


@pytest.mark.parametrize("name", predictor.METHODS)
def test_float64_event_reconstruction_matches_training_predictions(name):
    f = inputs()
    model = predictor.Dynamics(name).eval().requires_grad_(False)
    out = model(f)
    m = d.member(out, name)
    ref = m.forecast()
    np.testing.assert_allclose(ref.state, out["physical"].numpy(), atol=3e-7)
    np.testing.assert_allclose(
        ref.probability, out["logit"].sigmoid().numpy(), atol=2e-7
    )
    np.testing.assert_allclose(m.events, out["events"].numpy(), atol=2e-7)
    np.testing.assert_allclose(m.probability, out["weights"].numpy(), atol=2e-7)
    with pytest.raises(ValueError):
        d.average([m])


def test_first_and_position_outcomes_are_not_interchangeable():
    m = example()
    actual = np.zeros((2, 7, 4, 5))
    safe, rows = d.diagnostics(m, actual, np.full((2, 7), 4))
    positive, other = d.diagnostics(m, actual, np.zeros((2, 7), int))
    assert safe["on_strike"] is None and positive["no_strike"] is None
    np.testing.assert_array_equal(rows["location_nll"], other["location_nll"])
    with pytest.raises(ValueError):
        m.event_loss(np.full((2, 7), 5))
    with pytest.raises(ValueError):
        replace(m, scales=m.scales * 0.0).forecast()


def test_decisions_and_density_have_separate_gates():
    baseline = {
        "location_nll": {"hi": -0.001},
        "endpoint_m": {"hi": 0.00085},
        "useful": {"lo": 0.0},
        "strike": {"delta": 0.0},
        "held": {"delta": 0.0},
    }
    original = {**baseline, "useful": {"lo": 0.02}}
    result = study.verdict({"split-single": baseline, "split-ensemble": original})
    assert result == dict(forecast=True, decisions=False, versus_ensemble=True)
    for name, value in [("location_nll", 0.0), ("endpoint_m", 0.001)]:
        changed = {**original, name: {"hi": value}}
        assert not study.verdict({"split-single": changed, "split-ensemble": original})[
            "forecast"
        ]
