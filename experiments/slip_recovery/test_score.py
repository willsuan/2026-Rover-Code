"""Equal render budget, drive-level comparisons and grouped calibration."""

from __future__ import annotations
import numpy as np
import pytest
from ground_motion import profile
from . import bounds as B, predict as Q, protocol as P, evaluate as E


def test_same_model_budget_and_recipe():
    assert len(set(P.NAMES)) == 6
    assert P.source("hard") == P.source("tail")
    assert P.source("random") == "random"
    for seed in P.SEEDS:
        r = P.Recipe.make(seed, False)
        assert r.epochs == 48 and r.batch == 96
    with pytest.raises(ValueError):
        P.Recipe.make(1000, False)
    with pytest.raises(ValueError):
        P.source("dev")


def test_per_drive_selection_avoids_multiplying_presentations():
    summary = P.score(
        np.array([0.02, 0.02, *[0.01, 0.12, 0.01, 0.08, 0.01, 0.04, 0.01, 0.00]]), 2, 2
    )
    assert summary["random"] == pytest.approx(0.01)
    assert summary["hard"] == pytest.approx(0.06)
    assert summary["objective"] == pytest.approx(0.5 * (0.025 + 0.035 + 0.25 * 0.0575))
    for base, k in ((2, 1), (1, 2), (0, 2), (2, 4)):
        with pytest.raises(ValueError):
            P.score(np.zeros(10), base, k)


def targets(n=40):
    y = np.zeros((4, n, 4))
    y[:, :, Q.SCALE] = 0.2
    y[:, :, Q.END] = 0.01
    y[3, n // 2 :, Q.END] = 0.10
    return y


def test_one_group_one_entry_per_drive():
    y = targets()
    y[3, -1, Q.END] = 0.3
    cuts = B.fit(y)
    assert cuts["groups"]["hard"]["rank"] == 20
    assert cuts["groups"]["random"]["n"] == 20
    assert cuts["worst"] == pytest.approx(1.5)
    assert cuts["pooled"]["cut"] == pytest.approx(0.5)
    r = B.check(cuts, y)
    assert r["worst"]["all_covered"] == 40
    assert r["pooled"]["all_covered"] == 39
    assert r["pooled"]["covered"] == 159
    assert r["worst"]["radius"]["mean"] == pytest.approx(0.3)


def test_decline_small_and_malformed_bins():
    y = targets(36)
    limits = B.fit(y)
    assert limits["worst"] is None and B.check(limits, y)["worst"] is None
    for bad in (y[:3], y[:, :-1], y[..., 1:], y * 0):
        with pytest.raises(ValueError):
            B.fit(bad)
    y[0, 1, 0] = np.inf
    with pytest.raises(ValueError):
        B.fit(y)


def test_hold_out_repeats_are_paired_before_aggregation():
    data = targets(10)
    data[:, :, Q.END] = np.arange(10)
    split = E.pair_splits([dict(a=data), dict(a=data + 10)])
    a = split["hard"]["a"]
    assert a.shape == (4, 10, 4)
    np.testing.assert_array_equal(
        a[0, :, Q.END], list(range(5, 10)) + list(range(15, 20))
    )
    with pytest.raises(ValueError):
        E.pair_splits([dict(a=data), dict(b=data)])
    with pytest.raises(ValueError):
        E.pair_splits([dict(a=data[:, :9])] * 2)
    with pytest.raises(ValueError):
        E.pair_splits([])


def test_report_once_per_trajectory_and_tail():
    data = targets()
    data[0, 0, Q.END] = 0.29
    y = E.overview(data)
    assert y["ends"]["n"] == 40
    assert y["over80"] == 0
    assert y["any_over80"] == 21
    assert y["individual_over200"] == y["any_over200"] == 1
    a = {Q.seed_name(name, k): data.copy() for name in P.NAMES for k in P.SEEDS}
    a[Q.seed_name("dual-hard", P.SEEDS[1])][..., Q.END] += 0.03
    assert Q.seed_means(a)["dual-hard"][0, 0, Q.END] == pytest.approx(0.30)


def test_observer_inputs_have_no_latent_label_channel():
    # Alter only the score reference. Model velocities and scales cannot change.
    from ground_motion import corpus
    from visual_motion import optical

    raw = {
        "raw": np.zeros((3, 50, 3), "f4"),
        "images": np.zeros((3, 50, len(optical.SOLVERS), optical.WIDTH), "f4"),
        "quality": np.zeros((3, 50, optical.QUALITY), "f4"),
        "ground": np.zeros((3, 50, 20), "f4"),
    }
    raw["raw"][:, :, 0:2] = 0.4
    labels = np.zeros((3, 50, 3), "f4")
    data = corpus.Dataset(raw, labels, {}, (), (), ())
    models = profile.load().models
    x = data.view("dual")
    a = Q.measure(data, models)
    labels[:, :, :2] = 0.7
    b = Q.measure(data, models)
    y = data.view("dual")
    for k in vars(x):
        np.testing.assert_array_equal(getattr(x, k), getattr(y, k))
    for key in models:
        assert (b[key][:, Q.MISSING] == 50).all()
        np.testing.assert_array_equal(a[key][:, Q.END], a["local"][:, Q.END])
        assert np.all(a[key][:, Q.SCALE] == b[key][:, Q.SCALE])
        assert np.all(a[key][:, Q.END] != b[key][:, Q.END])


def test_risk_term_matches_standard_when_disabled_and_has_gradient():
    torch = pytest.importorskip("torch")
    from . import fit
    from ground_motion import train as T
    from dataclasses import replace

    cfg = P.Recipe.make(P.SEEDS[0], True)
    x = torch.tensor([0.02, 0.1, 0.4, 0.01, 1.0], requires_grad=True)

    class Example:
        def errors(self, model):
            y = model[:, None].expand(-1, 6)
            return y, y, 0.1 + torch.ones_like(y)

    b = Example()
    original = T.reference.Examples.loss(b, x)
    assert torch.isclose(original, fit.risk(b, x, replace(cfg, extra_weight=0.0)))
    result = fit.risk(b, x, cfg)
    assert result.item() > original.item()
    result.backward()
    assert torch.isfinite(x.grad).all()
    assert x.grad[-1] > x.grad[0] > 0.0
