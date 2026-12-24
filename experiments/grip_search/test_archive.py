"""Audit selection, inherited holds and independent transfer verification."""

from __future__ import annotations
import pytest
from collections import Counter
import numpy as np
from dataclasses import asdict
from . import archive as A, score


def test_independent_balanced_fixtures():
    seeds = set()
    for pilot in (False, True):
        for part, n in zip(A.PARTS, A.COUNTS, strict=True):
            count = 12 if pilot else n
            items = [A.fixture(part, i, pilot) for i in range(count)]
            for r in items:
                assert r.seed not in seeds and r.seed != 49560006
                seeds.add(r.seed)
            assert set(Counter(x.style for x in items).values()) == {count // 6}
            if not pilot:
                cells = Counter(
                    (x.style, x.label if part == "negative" else x.case) for x in items
                )
                assert len(set(cells.values())) == 1
            if part == "small":
                for x in items:
                    ((_, y, length, w, h),) = x.obstacles()
                    assert (
                        0.005 <= h <= 0.0085
                        and 0.005 <= min(length, w) <= max(length, w) <= 0.014
                    )
                    assert 0.022 <= abs(y) - w / 2 <= 0.034
            with pytest.raises(ValueError):
                A.fixture(part, count, pilot)
    with pytest.raises(ValueError):
        A.fixture("unplanned", 0, True)


def sample():
    row = dict(
        capture="f" * 64,
        index=0,
        scene=asdict(A.fixture("stress0", 0, True)),
        status="veto",
        counts={"sweep": 49, "available": 1},
        outcomes={},
    )
    for k in A.B.METHODS:
        attempt = k in ("adaptive", "first", "balance")
        passed = attempt and k != "adaptive"
        row["outcomes"][k] = dict(
            proposed=attempt,
            selected=attempt,
            wrong_tool=False,
            mechanical=attempt,
            visible=True if attempt else None,
            verified=passed,
            physical="verified" if passed else None,
            witness="verified" if passed else None,
            unintended_contact=k == "adaptive",
            frames=5,
            outcome="observed" if attempt else "height_veto",
            error_m=0.01 if passed else None,
        )
    return row


def test_consistent_arms_and_distinct_comparisons():
    row = sample()
    events = A.vector(row)
    A.validate({"events": events[None]}, 1)
    summary = score.describe([row], full=True)
    assert summary["effects"]["first_minus_alternate"]["verified"]["mean"] == 1.0
    assert summary["effects"]["first_minus_adaptive"]["verified"]["mean"] == 1.0
    assert (
        summary["effects"]["first_minus_adaptive"]["unintended_contact"]["mean"] == -1.0
    )
    assert summary["inspect"][0]["collisions"] == ["adaptive"]
    with pytest.raises(ValueError):
        A.validate({"events": events.astype(float)[None]}, 1)
    with pytest.raises(ValueError):
        A.validate({"events": np.full_like(events, 2)[None]}, 1)


@pytest.mark.parametrize(
    "field,value",
    [
        ("verified", 1),
        ("frames", 9),
        ("wrong_tool", True),
        ("witness", "unknown"),
        ("visible", False),
        ("physical", "failed"),
        ("unintended_contact", True),
        ("proposed", False),
        ("mechanical", False),
        ("selected", False),
    ],
)
def test_cannot_promote_by_changing_one_record(field, value):
    row = sample()
    row["outcomes"]["first"][field] = value
    with pytest.raises(ValueError):
        A.vector(row)


@pytest.mark.parametrize(
    "change", ["substitute", "status", "counts", "methods", "attempt", "capture"]
)
def test_reject_changed_decision_or_image(change):
    row = sample()
    if change == "substitute":
        row["outcomes"]["alternate"] = row["outcomes"]["adaptive"]
    elif change == "status":
        row["status"] = "retained"
    elif change == "counts":
        row["counts"]["available"] = 4
    elif change == "methods":
        del row["outcomes"]["first"]
    elif change == "attempt":
        row["outcomes"]["adaptive"]["proposed"] = False
    else:
        with pytest.raises(ValueError):
            A.read({"sha256": "other"}, b"bad", None, None)
        return
    with pytest.raises(ValueError):
        A.vector(row)
