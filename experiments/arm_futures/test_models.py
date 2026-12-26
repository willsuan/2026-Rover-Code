"""Tiny numerical and information-boundary tests for the CPU experiments."""

from __future__ import annotations

from dataclasses import replace
import numpy as np
import pytest

torch = pytest.importorskip("torch")


def samples():
    from . import candidates as C, learn, models as M

    rng = np.random.default_rng(8)
    n = 6
    state = rng.normal(size=(n, C.STATE)).astype("f")
    history = rng.normal(size=(n, *C.HISTORY)).astype("f")
    images = rng.normal(size=(n, *C.IMAGE)).astype("f")
    actions = rng.normal(size=(n, C.K, 4)).astype("f") * 3.0
    mask = np.zeros((n, C.K), bool)
    mask[1:, 0:3] = True
    rows = M.Observations.from_arrays(state, images, history, actions, mask)
    y = torch.zeros(n, C.K, 7)
    y[1:, :3, 2] = 1.0
    y[1:, :3, :2] = rows.actions[1:, :3, 2:] + 0.02
    y[1:, :3, 6] = 1.0
    return learn.Dataset(rows, y, [], "pilot")


def test_prediction_boundaries():
    from . import decide, models as M

    d = samples()
    obs = d.observations
    goals = M.requested(obs.state)
    assert goals.shape == (6, len(M.MARKERS), 2)
    assert torch.allclose(goals.norm(dim=2)[:, -1], torch.ones(6))
    slots = decide.select(None, "geometry", obs, goals)
    assert (slots[0] == -1).all() and (slots[1:] >= 0).all() and (slots[1:] < 3).all()
    with pytest.raises(ValueError):
        decide.select(None, "geometry", obs, goals * 5.0)


def test_numerical_paths_exclude_labels_and_mask_missing_candidates():
    from . import decide, learn, models as M

    learn.configure()
    d = samples()
    obs = d.observations
    goals = M.requested(obs.state)
    members = {}
    for kind in M.KINDS:
        model, _ = learn.fit(
            kind, 0, d, d, pilot=True, teachers=members.get("latent", ())
        )
        members[kind] = (model,)
    policies = learn.Policies(members, learn.linear(d), {}, "test")
    for method in decide.METHODS:
        first = decide.select(policies, method, obs, goals)
        assert (first[0] == -1).all() and (first[1:] < 3).all()
        alt = replace(obs, images=obs.images.flip(1))
        assert torch.equal(decide.select(policies, method, alt, goals), first)
        scores = decide.predict(policies, method, obs, goals).score
        reversed_obs = replace(obs, actions=obs.actions.flip(1), mask=obs.mask.flip(1))
        reversed_scores = decide.predict(policies, method, reversed_obs, goals).score
        torch.testing.assert_close(reversed_scores.flip(-1), scores)
        padded = replace(obs, actions=obs.actions.masked_fill(~obs.mask[..., None], 80))
        assert torch.equal(decide.select(policies, method, padded, goals), first)
    hidden = replace(obs, actions=obs.actions.flip(1))
    present = decide.predict(policies, "blind", obs, goals)
    changed = decide.predict(policies, "blind", hidden, goals)
    assert torch.equal(present.score, changed.score)
    assert torch.equal(present.terminal, changed.terminal)


def test_every_marker_charged_for_a_failed_lift():
    from . import score

    rows = [
        dict(rollouts=[], prefix=None),
        dict(
            rollouts=[
                dict(
                    verified=False, lost=True, unintended_contact=False, mechanical=True
                )
            ],
            prefix=None,
        ),
    ]
    events, error = score.event_rates(rows, np.full((2, 13), -1), np.zeros((2, 13, 2)))
    assert events["lost"].sum() == 13 and events["holds"].sum() == 13
    assert np.isnan(error).all() and not events["within_10"].any()


def test_diagnostic_action_cycle_and_whole_start_intervals():
    from . import score

    obs = samples().observations
    shifted = score.misalign(obs)
    assert torch.equal(shifted.actions[~obs.mask], obs.actions[~obs.mask])
    assert torch.equal(shifted.actions[1:, :3], obs.actions[1:, [1, 2, 0]])
    yes = np.array([[True] * 13, [False] * 13])
    events = {
        k: yes
        for k in ("within_5", "within_10", "verified", "lost", "unintended_contact")
    }
    c = score.contrast(events, {k: ~v for k, v in events.items()})["within_5"]
    assert c["interval95"] == [-100.0, 100.0]
    assert c["gains"] == c["regressions"] == 13
    assert c["positive"] == c["negative"] == 1


def test_distillation_has_no_input_for_future_labels():
    from . import models as M

    obs = samples().observations
    student = M.Model("distilled")
    teacher = M.Model("latent")
    goals = M.requested(obs.state)
    with pytest.raises(ValueError, match="cannot consume"):
        M.supervised(student, obs, None, goals)
    with pytest.raises(ValueError, match="teacher"):
        M.imitate(student, (), obs, goals)
    M.imitate(student, (teacher,), obs, goals).backward()
    assert not any(p.grad is not None for p in teacher.parameters())
    assert any(p.grad is not None for p in student.parameters())


def test_world_trajectory_is_a_separate_frozen_diagnostic():
    from . import models as M, trajectory as F, learn

    data = samples()
    obs = data.observations
    obs.state[:, :8] = 0
    obs.state[:, 3] = 1.0
    obs.actions[..., 2:] = torch.tensor([[1.0, 0.0]])
    path = F.geometry(obs)
    assert np.allclose(path[..., 0, :], [0.5, 0.083, 0.384])
    assert np.allclose(path[..., -1, :], [0.49, -0.114, 0.276])
    for example in path:
        data.rows.append(
            dict(
                rollouts=[dict(trajectory=dict(path_m=row + 0.001)) for row in example]
            )
        )
    teacher = M.Model("latent").requires_grad_(False)
    weights = F.fit(data, (teacher,))
    policies = learn.Policies(dict(latent=(teacher,)), None, {}, "sample", weights)
    result = F.evaluate(data, policies)
    assert result["starts"] == 5
    assert result["methods"]["geometry"]["avg_mm"] == pytest.approx(np.sqrt(3))
    assert result["methods"]["latent"]["avg_mm"] < 1.0
    assert result["methods"]["ridge"]["avg_mm"] < 1.0
