import numpy as np
import pytest

from . import metrics as m, evaluate, calibration, predict, dataset


def test_tied_rank_precision_and_roc():
    x = np.full((2, 7), 0.3)
    y = np.zeros_like(x, bool)
    y[1, :2] = True
    eq = m.discrimination(x, y)
    assert eq["auroc"] == 0.5 and eq["average_precision"] == pytest.approx(2 / 14)
    x[y] = 0.8
    best = m.discrimination(x, y)
    assert best["auroc"] == best["average_precision"] == 1.0
    wrong = m.discrimination(1 - x, y)
    assert wrong["auroc"] == 0.0 and wrong["average_precision"] == pytest.approx(2 / 14)
    assert m.discrimination(x, ~(y | True))["auroc"] is None
    assert m.probability(y.astype(float), y)["brier"] == 0.0


def test_hold_cannot_index_last_alternative_or_look_like_progress():
    # Scene 0 has one bad alternative at -1 but no plan admitted.
    # Scene 1 has no viable pass, scene 2 has only an eventful selection.
    # Scene 3 takes the best possible clear drive.
    end = np.zeros((4, 7, 3))
    end[3, 2, 0] = 1.2
    contact = np.zeros((4, 7), bool)
    contact[0, -1] = True
    contact[1] = True
    contact[2, 0] = True
    keep = np.zeros_like(contact)
    keep[2, 0] = keep[3, 2] = True
    result, rows, index = m.explain(end, end, contact, keep)
    assert np.all(index[:2] == -1)
    assert rows["straight_contact"].tolist() == [False, False, True, False]
    assert result["event_admitted"] == dict(count=1, n=3, rate=1 / 3)
    assert result["held_despite_option"]["count"] == 1
    assert result["clear_choice_left"]["count"] == 1
    assert result["straight"]["contacted"] == dict(count=1, n=2, rate=0.5)
    assert result["straight"]["event_free_regret_m"]["maximum"] == 0
    assert result["straight"]["useful"] == dict(count=1, n=3, rate=1 / 3)
    assert result["offset"]["useful"]["n"] == 12
    assert result["offset"]["chosen_cost_m"]["n"] == 8


def test_reject_all_has_no_fabricated_mean_and_zero_retention():
    x = np.zeros((1, 7, 3))
    y = np.ones((1, 7), bool)
    summary, _, _ = m.explain(x, x, y, ~y)
    assert summary["straight"]["contacted"]["rate"] is None
    assert summary["straight"]["event_free_regret_m"] is None
    assert summary["straight"]["chosen_cost_m"] is None
    assert summary["offset"]["event_free_cost_m"] is None
    assert summary["retained"]["mean"] == 0.0


def test_panel_decisions_calibration_and_camera_isolation():
    rng = np.random.default_rng(49)
    n = 120
    event = rng.integers(0, 21, size=(n, 7), dtype="u1")
    event[:, 0] = 20
    event[:, 2] = 0
    truth = rng.normal(size=(n, 7, 3)).astype("f4")
    d = dataset.Data(
        np.zeros((n, 7, 20, 2, 50), "f4"),
        np.zeros((n, 7, 16), "f4"),
        truth,
        np.ones((n, 7), "f4"),
        np.ones(n, bool),
        truth,
        event,
    ).check(n)
    methods = {k: d.contact.astype(float) for k in predict.METHODS}
    limits = calibration.thresholds(methods, d.supported, d.contact)
    result, arrays = evaluate.assess(d, methods, limits, samples=100)
    for arm in predict.METHODS:
        stat = result["levels"]["1"]["arms"][arm]
        assert stat["clear_choice_left"]["rate"] == 1.0
        assert stat["straight"]["useful"]["rate"] == 1.0
        assert stat["event_admitted"]["count"] == 0
    assert (arrays["retained_5_paired"] == ~d.contact).all()
    evaluate.check_sensor_control(arrays, arrays, "masked")
    with pytest.raises(ValueError, match="missing observation"):
        evaluate.check_sensor_control(arrays, arrays, "blank")
    with pytest.raises(ValueError, match="blind"):
        evaluate.check_sensor_control(
            arrays, {**arrays, "scores_blind": 1 - methods["blind"]}, "substitute"
        )
    with pytest.raises(ValueError):
        calibration.thresholds({}, d.supported, d.contact)
