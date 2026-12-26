from copy import deepcopy
from types import SimpleNamespace

import numpy as np
import pytest

from edge_witness import support as P, reader as Y, source as X
from . import ambiguity as B, reader, trial as R


@pytest.fixture(scope="module")
def bank():
    return reader.prepare()


def test_assignments_are_global_within_each_eye():
    a = frozenset([1, 2])
    b = frozenset([2, 3])
    assert B.joint([(a, a), (b, b)]) == [2, 3, 3, 2]
    assert B.PAIRS[0] == ((0, 0), (0, 0))
    assert len(set(B.PAIRS)) == 25
    assert R.MIXED in B.PAIRS
    assert R.EXTRA["opposite_common"][1] in B.PAIRS
    assert R.EXTRA["diagonal_common"][1] not in B.PAIRS
    assert R.EXTRA["double_moved"][1] not in B.PAIRS


def test_mapped_indices_remain_outer_pixels_in_the_same_eye(bank):
    pixels = bank.plan.pixels
    for pair in (*B.PAIRS, *(v[1] for v in R.EXTRA.values())):
        columns, ids = B.address(pixels, bank.plan.width, pair)
        P.validate(ids, bank.plan.width)
        assert np.array_equal(P.eye(pixels[columns]), P.eye(ids))
        u, v = P.uv(ids)
        x, y = P.uv(pixels[columns])
        assert np.array_equal(
            np.column_stack((u - x, v - y)), np.array(pair)[P.eye(ids)]
        )


def test_equivalent_to_full_per_assignment_reprojection(bank):
    cameras, _ = Y.survey()
    plan = bank.plan
    rng = np.random.default_rng(51780)
    depth = plan.plane + rng.normal(0.0, 0.004, (5, len(plan.pixels)))
    depth[:, ::3] = np.nan
    depth[2:, ::7] = np.nan
    change = X.F.rotation(0.015)
    data = B.diagnostic(bank, depth, change)
    for j, pair in enumerate(B.PAIRS):
        columns, ids = B.address(plan.pixels, plan.width, pair)
        xy, plane = P.project(cameras, ids)
        alternate = P.Strip(
            plan.width, ids, xy, plane, plan.side[columns], plan.limit[columns]
        )
        individual = P.diagnostic(alternate, depth[:, columns], change)
        assert individual["positive"] == data["positive"][j]
        assert individual["identity"]["outside"] == data["outside_identity"][j]
        assert individual["candidate"]["outside"] == data["outside_candidate"][j]
        assert individual["candidate"]["near"] == data["near_candidate"][j]


def sample():
    return dict(
        positive=[9] * 25,
        outside_identity=[5] * 25,
        outside_candidate=[4] * 25,
        near_candidate=[4] * 25,
    )


def test_universal_veto_and_two_sided_ambiguity():
    data = sample()
    assert all(B.decision(data).values())
    data["outside_candidate"][-1] = 2
    saved = B.decision(data)
    assert saved["grouped"] and saved["strict"]
    assert not saved["bounded"] and not saved["strict_bounded"]
    data["outside_identity"][1] = 0
    uncertain = B.decision(data)
    assert not uncertain["bounded"] and uncertain["strict_bounded"]


def test_corroboration_cannot_mix_positive_and_permitted_assignments():
    data = sample()
    data["outside_candidate"][4] = 1
    data["near_candidate"][4] = 0
    response = B.decision(data)
    assert not response["bounded"]
    assert response["strict_bounded"]


def test_abstention_on_missing_evidence(bank):
    depth = np.full((P.BURST, len(bank.plan.pixels)), np.nan)
    proposed = X.F.rotation(X.F.LARGE)
    assert not any(B.assess(bank, depth, None, "prior_hold")["withdraw"].values())
    measured = B.assess(bank, depth, proposed, "ambiguous")
    assert measured["withdraw"] == dict(
        grouped=False, strict=True, bounded=False, strict_bounded=True
    )
    with pytest.raises(ValueError, match="depth shape"):
        B.assess(bank, depth[:, :-1], proposed, "ambiguous")
    with pytest.raises(ValueError, match="224-pixel"):
        B.Bank.build([], SimpleNamespace(width=160))


@pytest.mark.parametrize(
    "fault", ["missing", "malformed", "control", "support", "counts"]
)
def test_changed_evidence_is_detected(bank, fault):
    depth = np.broadcast_to(bank.plan.plane, (5, len(bank.plan.plane))).copy()
    change = X.F.rotation(X.F.LARGE)
    expected = Y.assess(bank.plan, depth, change, "ambiguous")
    measured = B.assess(bank, depth, change, "ambiguous")
    n = len(bank.plan.pixels)
    data = deepcopy(measured["evidence"])
    assert B.verify(data, expected, n) == measured["withdraw"]
    if fault == "missing":
        data = None
    if fault == "malformed":
        data["positive"].pop()
    if fault == "control":
        expected["withdraw"]["strict"] = not measured["withdraw"]["strict"]
    if fault == "support":
        expected["evidence"]["identity"]["outside"] += 1
    if fault == "counts":
        data["outside_candidate"][4] = n + 1
    with pytest.raises(ValueError):
        B.verify(data, expected, n)
