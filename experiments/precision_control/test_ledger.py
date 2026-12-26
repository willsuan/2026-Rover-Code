"""Checks that do not need a simulator, image library or numerical model."""

from __future__ import annotations

from copy import deepcopy
import numpy as np
import pytest

from . import ledger as L


def arrival(part, arm):
    pairs = 83 if part in ("ordinary", "restored") else 75
    if arm in ("precision", "keyframe"):
        pairs = (pairs + 1) // 2
    if part == "blind" or arm == "local":
        pairs = 0
    return dict(
        success=True,
        declined=False,
        rerouted=False,
        unsettled=False,
        reason="",
        hold_ms=None,
        first_ms=None,
        observed_ms=None,
        geometry=None,
        calls=36,
        delivered=pairs,
        supported=0,
        peak_n=0.0,
        **{k: 0.0 for k in L.MEASURES},
    )


def sample():
    return {p: [{a: arrival(p, a) for a in L.ARMS} for _ in range(2)] for p in L.PARTS}


def test_ledger_keeps_refusals_counts_losses_and_does_not_promote_pilots(tmp_path):
    rows = sample()
    primary = rows["combined"]
    for arm in L.ARMS:
        primary[0][arm].update(
            declined=True,
            success=False,
            reason="no_clear_option",
            hold_ms=0,
            calls=0,
            delivered=0,
            **{k: None for k in L.DRIFT},
        )
    for part in set(L.PARTS) - {"combined", "ordinary", "changed"}:
        rows[part][0] = deepcopy(primary[0])
    primary[1]["targeted"].update(success=False, end_m=0.0800000001)
    encoded = L.export(rows)
    data = L.read(encoded, pilot=True)
    result = L.compare(data["combined"])
    diff = result["precision_minus"]["targeted"]
    assert result["refusals"] == {"no_clear_option": 1}
    assert result["requests"] == 2 and result["started"] == 1
    assert diff["all"]["success"]["mean"] == 0.5
    assert diff["gains"] == [1] and diff["departures"] is None
    assert not L.report(encoded, {}, True)["decision"]["followup_simulation_only"]
    key = L.save(tmp_path, encoded, {}, True, False)
    assert key == L.verify(tmp_path, pilot=True)
    with pytest.raises(ValueError):
        L.verify(tmp_path, pilot=False)


@pytest.mark.parametrize("k,limit", L.LIMIT.items())
def test_rounding_never_moves_a_threshold(k, limit):
    for x in (np.nextafter(limit, -np.inf), limit, np.nextafter(limit, np.inf)):
        assert (L.number(k, L.encode(k, x)) > limit) == (x > limit)


def test_clock_contact_and_latch_are_distinct():
    r = dict(
        arrival("combined", "precision"),
        success=False,
        first_ms=102,
        peak_n=2.0,
        geometry="test",
    )
    assert L.check("combined", "precision", r)["missed"]
    delayed = dict(r, hold_ms=120, observed_ms=120, calls=1, reason="contact")
    evidence = L.check("combined", "precision", delayed)
    assert evidence["late"] and not evidence["missed"]
    assert evidence["held_after_start"]
    for field, value in (
        ("success", True),
        ("calls", 2),
        ("first_ms", 122),
        ("peak_n", 1.0),
        ("geometry", None),
    ):
        with pytest.raises(ValueError):
            L.check("combined", "precision", dict(delayed, **{field: value}))
    with pytest.raises(ValueError):
        L.number("observed_ms", "102")


def test_reject_missing_and_appearance_dependent_records():
    rows = sample()
    blob = L.export(rows).splitlines(keepends=True)
    with pytest.raises(ValueError, match="request"):
        L.read(b"".join(blob[:2] + blob[3:]), True)
    rows["blind"][0]["local"]["tracking_m"] = 0.1
    with pytest.raises(ValueError, match="appearance"):
        L.read(L.export(rows), True)


def test_gate_can_be_vetoed_by_one_adverse_arm():
    rows = sample()
    for trial in rows["combined"]:
        trial["targeted"].update(success=False, end_m=0.09)
    data = L.read(L.export(rows), True)
    results = {p: L.compare(data[p]) for p in ("combined", "glare")}
    assert L.decision(results, False)["followup_simulation_only"]
    assert not L.decision(results, True)["followup_simulation_only"]
    results["glare"]["arms"]["precision"]["strike"] = 1
    gate = L.decision(results, False)
    assert not gate["followup_simulation_only"]
    assert gate["failed"][0]["failures"] == ["more_strikes"]


@pytest.mark.skipif(not (L.HERE / L.CSV).exists(), reason="measurements not released")
def test_published_comparison():
    L.verify(L.HERE)
