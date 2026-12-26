"""Do not let different departure decisions change the denominator."""

import pytest

from . import results


def entry(i, *, arrival=False, declined=False, strike=False):
    return dict(
        id=f"A/{i}",
        outcome=dict(
            success=arrival,
            strike=strike,
            declined=declined,
            unsettled=False,
            rerouted=False,
            end_m=3.0 if declined else 0.05,
        ),
        reason="hold" if declined else "",
        impact={},
        probe=None,
        sweep=None,
    )


def test_paired_changes_include_both_directions_of_decline():
    old = [entry(0, declined=True), entry(1, arrival=True), entry(2, strike=True)]
    new = [entry(0, arrival=True), entry(1, declined=True), entry(2, arrival=True)]
    row = results.compare(new, old)
    delta = row["bootstrap"]["candidate_minus_reference"]
    assert delta["success"]["mean"] == pytest.approx(1 / 3)
    assert delta["strike"]["mean"] == pytest.approx(-1 / 3)
    assert row["forfeited"] == ["A/1"]
    assert row["recovered"] == ["A/0"]
    assert row["removed_strikes"] == ["A/2"]
    assert results.summarize(new)["median_m"] == 0.05


def test_equal_strikes_do_not_meet_joint_criterion():
    candidate = [entry(i, arrival=True) for i in range(50)]
    old = [entry(i, declined=True) for i in range(50)]
    assert not results.recommend(
        results.table(dict(candidate=candidate, prior=old, selected=old))
    )
    old[0] = entry(0, strike=True)
    assert results.recommend(
        results.table(dict(candidate=candidate, prior=old, selected=old))
    )


def test_invalid_pairs_and_absent_departures():
    assert results.summarize([entry(0, declined=True)])["median_m"] is None
    with pytest.raises(ValueError):
        results.compare([entry(0), entry(0)], [entry(0), entry(0)])
    with pytest.raises(ValueError):
        results.compare([entry(1), entry(2)], [entry(2), entry(1)])
