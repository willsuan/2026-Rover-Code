"""Direct goal conditioning, fixed controls and non-negotiable geometry checks."""

from dataclasses import dataclass, replace
from types import SimpleNamespace

import numpy as np
import pytest

torch = pytest.importorskip("torch")


def test_sampling_is_separate_from_the_templates_and_fitted_starts():
    from . import command_trial as T, trial

    seeds = set()
    for pilot in (False, True):
        for key, n in trial.SIZES.items():
            seeds.update(
                trial.fixture(key, i, pilot).seed for i in range(12 if pilot else n)
            )
        for part, n in T.SIZES.items():
            for i in range(12 if pilot else n):
                item = T.fixture(part, i, pilot)
                assert item.seed not in seeds
                seeds.add(item.seed)
                q = T.marker(item.seed)
                assert np.array_equal(q, T.marker(item.seed))
                assert 0 < np.linalg.norm(q) < 12
                assert (
                    item.label != "pick" if part == "negative" else item.label == "pick"
                )


def test_inverse_consumes_requested_coordinates_and_known_observations_only():
    from . import inverse, learn, models as M
    from .test_models import samples

    learn.configure()
    data = samples()
    obs = data.observations.select(slice(1, None))
    x = M.requested(obs.state)[:, 1]
    initial = inverse.Inverse()
    result, spread = inverse.infer((initial,), obs, x)
    measured = obs.actions[:, 0, 2:] - obs.actions[:, 0, :2]
    torch.testing.assert_close(result, (x - measured) * M.UNIT)
    assert not spread.any()
    fit, records = inverse.fit(data, data, 0, True)
    assert np.isfinite(records[-1]["dev_command_mae_mm"])
    y, _ = inverse.infer((fit,), obs, x)
    assert torch.max(abs(y - result)) <= inverse.LIMIT_MM + 1e-6
    translated = replace(obs, actions=obs.actions + 1)
    z, _ = inverse.infer((fit,), translated, x)
    torch.testing.assert_close(y, z)
    with pytest.raises(ValueError):
        inverse.infer((fit,), obs, x * 5)
    with pytest.raises(ValueError):
        inverse.infer(
            (fit,), data.observations, M.requested(data.observations.state)[:, 0]
        )


def test_projection_and_batched_action_shape_do_not_authorize_padding():
    from . import continuous as P, models as M
    from .test_models import samples

    obs = samples().observations.select(slice(1, 2))
    for grid in (P.COARSE, P.FINE):
        mm = P.project(grid + [17, 8])
        assert np.linalg.norm(mm, axis=1).max() <= P.RADIUS_MM + 1e-8
        obs2 = P.alternative(obs, mm)
        assert obs2.mask.sum().item() == len(grid)
        values = obs2.actions[obs2.mask].numpy() * M.UNIT
        assert np.allclose(values[:, :2], mm, atol=1e-5, rtol=0)
        assert np.allclose(
            values[:, 2:] - values[:, :2], P.center(obs), atol=1e-5, rtol=0
        )
    assert len(P.COARSE) + len(P.FINE) == 218
    for invalid in ([np.nan, 1], [np.inf, 3], [1, 2, 3]):
        with pytest.raises(ValueError):
            P.project(invalid)


def test_every_new_goal_requires_a_separate_receiving_screen(monkeypatch):
    from . import continuous as P, candidates as C
    from grip_depth.placement import Landing

    @dataclass(frozen=True)
    class Release:
        choice: object
        landing: Landing

    pick = SimpleNamespace(chosen=SimpleNamespace(angle=0.0))
    original = Release(SimpleNamespace(pick=pick), Landing(True, (0.0, 0.0), 0, 1, 0.0))
    nearest = replace(
        original, landing=replace(original.landing, offset_m=(0.004, 0.0))
    )
    plan = SimpleNamespace(source=original, bank=(original, nearest))
    evidence = P.Envelope(tuple(), np.zeros((0, 2)))
    tested = []

    def check(source, offset, poses, obstacles):
        assert (
            source == original
            and poses is evidence.poses
            and obstacles is evidence.obstacles
        )
        tested.append(offset.copy())
        return len(tested) == 3

    monkeypatch.setattr(C, "admissible", check)
    assert P.screen(plan, None, 1, [12, 0]) == (nearest, 0.0, 0)
    decision, fraction, checks = P.screen(plan, evidence, 1, [12, 0])
    assert checks == 3 and fraction == 0.5
    assert decision.landing.offset_m == (0.008, 0.0)
    assert np.allclose(tested, [[0.012, 0], [0.010, 0], [0.008, 0]])
    assert P.screen(plan, evidence, 1, [12, 0]) == (nearest, 0.0, 4)


def test_early_failure_and_no_observation_remain_in_every_denominator():
    from . import command_trial as T, continuous as P

    value = dict(verified=False, lost=True, unintended_contact=False, mechanical=True)
    for key in P.METHODS:
        fail = T.events(dict(status="interrupted", rollouts=[value]), key)
        assert fail["lost"] and sum(fail.values()) == 1
        hold = T.events(dict(status="held", rollouts=[]), key)
        assert hold["holds"] and sum(hold.values()) == 1
        negative = T.events(dict(status="wrong_tool", rollouts=[]), key)
        assert negative["wrong_tool"] and sum(negative.values()) == 1


def test_checked_radial_clips_are_counted_in_a_canonical_report():
    from . import command_trial as T, command_score, continuous as P
    from rover_replay.records import canonical

    v = dict(verified=True, mechanical=True, error_mm=0.0, elapsed_ms=400)
    decision = dict(index=0, checked=1, fraction=1.0, raw_mm=[P.RADIUS_MM + 1, 0])
    row = dict(status="selected", rollouts=[v], choices={"inverse": decision})
    stats = command_score.stats(
        [row], "inverse", np.zeros((1, len(T.EVENTS)), np.uint8)
    )
    assert stats["screen"]["radial_clip"] == 1
    assert b'"radial_clip":1' in canonical(stats)


def test_finer_precision_comparisons_keep_holds_and_only_pair_verified_errors():
    from . import command_resolution as R, continuous as P

    errors = {k: [None, 1.2, 2.6] for k in P.METHODS}
    errors["inverse"] = [None, 0.9, None]
    result = R.summarize(errors)
    assert result["hits"]["inverse"]["1"] == result["hits"]["inverse"]["10"] == 1
    assert result["hits"]["analytic"]["10"] == 2
    difference = result["inverse_minus"]["analytic"]
    assert difference["both_verified"] == 1
    assert difference["error_mm"]["mean"] == pytest.approx(-0.3)
    assert difference["hits_pp"]["1"]["mean"] == pytest.approx(100 / 3)
    assert difference["hits_pp"]["10"]["mean"] == pytest.approx(-100 / 3)


def test_held_archive_keeps_the_original_scene_index(monkeypatch):
    from . import command_trial as T

    plan = SimpleNamespace(source=SimpleNamespace(proposed=False), bank=[])
    monkeypatch.setattr(T.calibrate, "unpack", lambda item: ({}, None, None))
    monkeypatch.setattr(T.C, "propose", lambda *args: plan)
    monkeypatch.setattr(T.R, "describe", lambda record: dict(proposed=False))
    row, data = T.generate(7, T.fixture("negative", 7, True), None, None)
    assert row["index"] == 7
    assert row["status"] == "held"
    assert row["rollouts"] == []
    assert np.all(data["events"][:, 0] == 1)


def test_command_search_with_untrained_models_never_exposes_more_than_a_single_offset():
    from . import continuous as P, learn, models as M
    from .test_models import samples

    learn.configure()
    obs = samples().observations.select(slice(1, 2))
    policy = SimpleNamespace(models={k: (M.Model(k).eval(),) for k in P.SEARCH})
    models = SimpleNamespace(policies=policy)
    goal = torch.tensor([[[0.2, -0.3]]])
    start = P.project([3.5, 7.1])
    for method in P.SEARCH:
        q, trace = P.search(obs, goal, models, method, start)
        assert q.shape == (2,) and np.isfinite(q).all()
        assert np.linalg.norm(q) <= P.RADIUS_MM + 1e-8
        assert trace["refined_score"] >= trace["coarse_score"] - 1e-5
