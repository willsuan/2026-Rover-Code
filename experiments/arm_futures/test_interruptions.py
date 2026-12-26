"""Post-departure simulation diagnostics cannot alter an earlier measurement."""

import pytest

pytest.importorskip("torch")


def test_fault_is_limited_to_the_current_simulation_call(monkeypatch):
    from . import interruptions as I

    def source(**kwargs):
        return dict(fault=kwargs.get("fault"), injected="fault" in kwargs)

    monkeypatch.setattr(I.G.guard_trial, "transfer", source)
    for key in I.CONDITIONS:
        with I.intervention(key):
            result = I.G.guard_trial.transfer()
            assert result["fault"] == (None if key == "nominal" else key)
        assert I.G.guard_trial.transfer is source
    with pytest.raises(ValueError):
        with I.intervention("arbitrary"):
            pass


def test_stops_and_holds_remain_in_the_physical_denominator():
    from . import interruptions as I

    records = {}
    for key in I.CONDITIONS:
        delivered = key == "nominal"
        records[key] = dict(
            verified=delivered,
            within_5=delivered,
            unintended_contact=False,
            lost=key == "slip",
            witness="verified" if delivered else "blocked",
            reason=None if delivered else key,
            since_trigger_ms=None if delivered else 128,
        )
    prediction = dict(events=dict(verified=1.0, unintended_contact=0.0, lost=0.0))
    values = I.summarize(
        [dict(slot=None), dict(slot=0, cases=records, forecast=prediction)]
    )
    for record in values.values():
        assert (record["n"], record["holds"], record["mechanical"]) == (2, 1, 1)
    assert values["nominal"]["verified"] == 1
    assert values["slip"]["risk"]["lost"]["brier"] == 1
    assert values["stuck"]["other_failure"] == 1
