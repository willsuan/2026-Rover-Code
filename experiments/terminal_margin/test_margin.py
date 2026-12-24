"""Protect the known-reference placement, fixed stop times and paired scoring."""

from copy import deepcopy
from dataclasses import asdict, replace

import pytest

pytest.importorskip("mujoco")
pytest.importorskip("cv2")
from rover_replay.records import parse, canonical
from corridor_study import choice, models, preflight
from corridor_study.test_experiment import Fake
from post_approach import region
from . import approach as a, archive, score


def test_bounds_and_required_association():
    c, s = a.exercise(744629, "combined", 0)
    survey = a.Survey(a.mission.Start.measure(c, s))
    r = s.request
    assert survey.plan("centered", r).xy == r.map_xy
    assert survey.plan("centered", r).aim == a.SHORT
    assert survey.plan("map", r).aim == 1.22
    assert region.lattice(a.SHORT)[:, 1].min() >= 1.15
    assert survey.plan("buffered", r).widen == 0.11
    assert survey.plan("close", r).xy == survey.plan("sight", r).xy
    assert survey.plan("close", r).xy is not None
    changed = replace(r, epoch=r.epoch + 1)
    for k in ("sight", "close", "buffered"):
        assert survey.plan(k, changed).xy is None
        assert survey.associate(k, s).request.prior == survey.plan(k, r).xy
    with pytest.raises(ValueError):
        a.Goal(r.map_xy, aim=1.165)
    with pytest.raises(ValueError):
        a.configuration(choice.Settings(), "missing")


@pytest.fixture(scope="module")
def case():
    bank = models.Suite(
        {"rolling": Fake()},
        {"learned": preflight.Mapper("fused")},
        {},
        choice.Settings(reserve=0.05, check_first=True, levels=0),
    )
    recipe = dict(seed=744629, part="test", settings=asdict(bank.settings))
    row, raw = a.scene(recipe, bank, 0)
    return recipe, parse(canonical(row)), raw


def test_fresh_exposures_and_unchanged_motion(case):
    recipe, row, raw = case
    archive.validate({k: v[None] for k, v in raw.items()}, 1)
    check = score.checked(row, raw, recipe)
    assert not raw["commands"][:, 360:].any()
    assert raw["peak"].shape == (len(a.ARMS), 430, 11)
    for key in a.ARMS:
        obs = row["arms"][key]["checks"]
        shots = [v for x in obs.values() for v in x["evidence"]["shots"]]
        assert len(set(shots)) == 6
        assert check[key]["base"]["index"] == check[key]["longer"]["index"] == 0
        assert check[key]["base"]["declined"] == check[key]["longer"]["declined"]
    with pytest.raises(ValueError):
        a.cut({}, a.TOTAL - 1)


@pytest.mark.parametrize("field", ["commands", "peak", "intended", "qpos"])
def test_invalid_extension_rejected(case, field):
    _, _, raw = case
    z = {k: v[None] for k, v in raw.items()}
    y = z[field].copy()
    y[0, 1, -1, 3 if field == "qpos" else -1] = 2.0
    z[field] = y
    with pytest.raises(ValueError):
        archive.validate(z, 1)


@pytest.mark.parametrize(
    "change", ["duplicate", "outcome", "movement", "force", "altered"]
)
def test_tampering_detected(case, change):
    recipe, record, fields = case
    row = deepcopy(record)
    raw = dict(fields)
    a1 = row["arms"]["map"]["checks"]
    last = a1["longer"]
    if change == "duplicate":
        last["evidence"]["shots"][1] = a1["base"]["evidence"]["shots"][1]
    if change == "outcome":
        last["outcome"]["score"]["success"] = not last["outcome"]["score"]["success"]
    if change == "movement":
        raw["twist"] = raw["twist"].copy()
        raw["twist"][0, -1, 0] = 1.0
    if change == "force":
        raw["peak"] = raw["peak"].copy()
        raw["peak"][0, -5, 4] = 4.0
    if change == "altered":
        row["scene"]["key"] += 1
    with pytest.raises(ValueError):
        score.checked(row, raw, recipe)


def test_compare_requires_same_ids():
    values = [dict.fromkeys(score.COUNTS, False) for _ in range(3)]
    for j, r in enumerate(values):
        r["index"] = j
    v = deepcopy(values)
    v[0]["unsettled"] = True
    v[1]["success"] = True
    x = score.diff(v, values)
    assert x["only_first"]["unsettled"] == 1
    assert x["only_second"]["success"] == 0
    assert x["candidate_minus_reference"]["success"]["mean"] == pytest.approx(1 / 3)
    with pytest.raises(ValueError):
        score.diff(v, values[::-1])
