"""The joint replay must retain holds, exact measurements and individual failures."""

from copy import deepcopy
from tempfile import TemporaryDirectory
from pathlib import Path
import cv2 as cv
import numpy as np
import pytest
from rover_replay.records import canonical, digest, parse

from . import demo, ledger as B, planner as P, reader as R, score, trial as L


@pytest.fixture(scope="module")
def env():
    cv.setNumThreads(1)
    return L.Context.load()


@pytest.fixture(scope="module")
def case(env):
    for i in range(12):
        row, times, _ = L.evaluate("matched", i, env, True)
        if any(v["observed"] for v in row["results"].values()):
            return parse(canonical(row)), times
    raise AssertionError("no complete development observations")


def test_original_actions_retained_and_composed(case, env):
    row, times = case
    arrays = B.vector(row, "matched", True, env)
    assert arrays["events"].shape == (len(P.POLICIES), len(B.EVENTS))
    assert arrays["states"].shape == (len(P.POLICIES), len(B.TESTS))
    plan = row["plan"]
    assert len(plan["actions"]) <= 2
    assert set(plan["actions"]) == set(row["results"]) == set(times["results"])
    summary = score.tally([row], env)
    assert summary["distinct_executions"] == len(row["results"])


def test_non_target_never_moves_even_when_planning_is_available(env, monkeypatch):
    def fail(*args, **kwargs):
        raise AssertionError("non-target physical trial")

    monkeypatch.setattr(L, "transfer", fail)
    row, elapsed, _ = L.evaluate("negative", 0, env, True)
    B.vector(row, "negative", True, env)
    assert not row["results"] and not elapsed["results"]
    for method in P.POLICIES:
        events, states = B.outcomes(row, method, env.models.profile.optical)
        assert events["wrong_tool"] or events["holds"]
        assert set(states.values()) == {"withheld"}


@pytest.mark.parametrize(
    "change", ["marker", "frozen", "result", "condition", "force", "initial"]
)
def test_changed_plan_or_hidden_physical_outcome_is_rejected(case, env, change):
    old, _ = case
    row = deepcopy(old)
    result = next(v for v in row["results"].values() if v["observed"])
    if change == "marker":
        row["plan"]["marker_mm"][0] += 0.1
        row["planning_sha256"] = digest(canonical(row["plan"]))
    elif change == "frozen":
        row["planning_sha256"] = "0" * 64
    elif change == "result":
        row["results"].pop(next(iter(row["results"])))
    elif change == "condition":
        result["observed"].pop("moved")
        result["lock"] = digest(canonical(result["observed"]))
    elif change == "force":
        result["raw"]["force_n"] = [9.0, 2.0, 1.0]
    else:
        result["before_error_mm"] = 10000
    with pytest.raises(ValueError):
        B.vector(row, "matched", True, env)


def test_changed_camera_cannot_be_saved_by_a_matching_accept_flag(case, env):
    old, _ = case
    row = deepcopy(old)
    v = next(v for v in row["results"].values() if v["observed"])
    v["observed"]["nominal"]["sensor"]["depth"] = "e" * 64
    v["lock"] = digest(canonical(v["observed"]))
    with pytest.raises(ValueError, match="camera input"):
        B.vector(row, "matched", True, env)


def test_terminal_estimate_cannot_claim_success_after_a_prior_hold():
    fake = dict(solves=0, decision=dict(state="confirmed", reason="held"))
    with pytest.raises(ValueError):
        B.check_observation(fake, [0, 0], True)


def test_contrast_preserves_losses_and_false_confirmations():
    answer = score.paired([0, 1, 0, 1], [1, 1, 0, 0])
    assert answer["gains"] == [3] and answer["losses"] == [0]
    assert answer["difference_pp"]["mean"] == 0.0
    flags = dict(within_5=False)
    stats = score.observation(flags, dict(nominal="confirmed"))
    assert stats["nominal_false"] == 1 and stats["nominal_true"] == 0
    flags["within_5"] = True
    stats = score.observation(flags, dict(nominal="withheld"))
    assert stats["nominal_missed"] == 1


def test_clock_cost_includes_preparation(case):
    row, samples = case
    result = score.timings([row], [samples])
    assert result["setup"]["n"] == 1
    for case_name, pair in result["charged"].items():
        if pair:
            before = result["prepared"][case_name]["combined"]["cpu_ms"][0]
            after = pair["combined"]["cpu_ms"][0]
            assert after - before == pytest.approx(samples["prepare"][0])
    broken = deepcopy(samples)
    broken["prepare"] = None
    with pytest.raises(ValueError):
        score.timings([row], [broken])
    with pytest.raises(ValueError):
        score.duration([0, np.nan])


def test_standalone_source_and_after_are_bound(case, env):
    row, _ = case
    with TemporaryDirectory() as folder:
        root = Path(folder)
        policy = next(
            name
            for name, key in row["plan"]["choices"].items()
            if key and row["results"][key]["observed"]
        )
        packet = demo.example(
            root, "matched", row, env, True, [policy], ["nominal"], False
        )
        selected = packet["branches"][row["plan"]["choices"][policy]]
        path = root / selected["observations"]["nominal"]["folder"]
        xy = row["plan"]["marker_mm"]
        before = root / "before"
        result = R.review(before, xy, after=path, maps=True, prepare=True)
        assert canonical(result["planning"]) == canonical(row["plan"])
        assert (
            not result["approval"]
            and not result["observation"]["executed_action_verified"]
        )
        binding = path / "static.json"
        meta = parse(binding.read_bytes())
        meta["before_sha256"] = "b" * 64
        binding.write_bytes(canonical(meta))
        with pytest.raises(ValueError):
            R.review(before, xy, after=path)


def test_wrist_change_preserves_the_pickup_and_both_optical_paths(env):
    from wrist_search import trial as wrist

    item = wrist.fixture("matched", 57)
    _, views = L.views_for(item)
    point = wrist.marker(item.seed)
    plan, report, _ = L.freeze(views, env.models.prior, point, 57)
    B.validate_plan(report)
    chosen = report["choices"]
    assert chosen["fixed"] == chosen["contact"]
    assert chosen["turn"] == chosen["combined"] != chosen["fixed"]
    premature = deepcopy(report)
    premature["actions"][chosen["fixed"]]["error_mm"] = 0.0
    with pytest.raises(ValueError, match="unauthorized wrist turn"):
        B.validate_plan(premature)
    source = L.T.G.fingerprint(views[2])
    old = views[0]["cameras"], views[2]
    earlier = R.D.Source.prepare(old, source)
    results = {}
    for name in ("fixed", "combined"):
        action = plan.choices[name]
        value, _, _ = L.transfer(item, views, action, point, earlier, source, env, 57)
        B.validate_result(value, report["actions"][chosen[name]], point, item.seed)
        results[chosen[name]] = value
    a, b = (results[chosen[k]]["raw"] for k in ("fixed", "combined"))
    assert a["prefix"] and a["prefix"] == b["prefix"]
    assert a["transfer"] != b["transfer"]
    assert a["force_n"] == b["force_n"]
    burden = score.burden([dict(plan=report, results=results)], "combined")
    assert burden["changed_ms"]["n"] == 1
    assert burden["changed_abs_turn_rad"]["mean"] > 0


def test_first_passing_recovery_is_distinct_from_turn_control(env):
    from grip_recourse import trial as recovery

    item = recovery.fixture("matched", 15)
    _, views = L.views_for(item)
    point = recovery.marker(item.seed)
    proposal, before, _ = L.freeze(views, env.models.prior, point, 15)
    B.validate_plan(before)
    choices = before["choices"]
    assert choices["fixed"] is None and choices["turn"] is None
    assert choices["contact"] == choices["combined"] is not None
    assert proposal.choices["combined"] is proposal.choices["contact"]
    damaged = deepcopy(before)
    damaged["grip"]["outcome"] = "unseen"
    with pytest.raises(ValueError, match="routing"):
        B.validate_plan(damaged)


def test_do_not_drop_a_grip_that_the_original_controller_admitted(case):
    installed = deepcopy(case[0]["plan"])
    assert installed["choices"]["fixed"] is not None
    installed["choices"]["turn"] = None
    with pytest.raises(ValueError, match="routing"):
        B.validate_plan(installed)
