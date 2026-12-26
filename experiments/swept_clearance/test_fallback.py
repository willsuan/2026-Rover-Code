"""The faster fallback can skip work only when the second route cannot be chosen."""

from types import SimpleNamespace

import pytest
from . import fallback


@pytest.mark.parametrize(
    "reason,choose_old",
    [
        ("", False),
        ("route_unobserved", False),
        ("terminal_clearance", True),
        ("no_swept_route", False),
        ("no_scheduled_clearance", True),
    ],
)
def test_eager_and_deferred_agree_without_relaxing_a_hold(
    monkeypatch, reason, choose_old
):
    calls = []
    plan = SimpleNamespace(held=bool(reason), reason=reason)
    old = object()

    def earlier(*args, **kwargs):
        calls.append("second proposal")
        return old

    def rank(*args):
        calls.append("ranking")
        return {"fallback": "selected" if choose_old else "candidate"}

    survey = SimpleNamespace(
        models={"agreement": SimpleNamespace(predict=lambda *_: None)},
        contour=lambda *_: None,
    )
    setup = SimpleNamespace(
        suite=SimpleNamespace(survey=survey), residuals=None, settings=None
    )
    bank = SimpleNamespace(setup=setup, weights=None)
    frame = SimpleNamespace(patch=SimpleNamespace(preview=None))
    monkeypatch.setattr(fallback.drive.previous.stereo.measure, "read", lambda _: frame)
    monkeypatch.setattr(
        fallback.planner, "select", lambda *_: SimpleNamespace(proposal=plan)
    )
    monkeypatch.setattr(fallback.choice, "resolve", earlier)
    monkeypatch.setattr(fallback.gate, "evaluate", rank)

    selected = fallback.choose(bank, None, None, None)
    assert selected == (("selected", old) if choose_old else ("candidate", plan))
    required = reason in fallback.gate.CLEARANCE_HOLDS
    assert calls == (["second proposal", "ranking"] if required else [])
    calls.clear()
    assert fallback.choose(bank, None, None, None, eager=True) == selected
    assert calls == (
        ["second proposal", "ranking"] if required else ["second proposal"]
    )


def test_timing_does_not_accept_a_changed_decline():
    plan = SimpleNamespace(
        held=True,
        reason="route_unobserved",
        command=None,
        knots=None,
        support=None,
        demand=None,
    )
    ref = dict(
        held=True,
        reason=plan.reason,
        command="declined",
        offsets=None,
        support=None,
        demand=None,
    )
    row = dict(choices={"fallback": "candidate"}, plans={"candidate": ref})
    fallback.check(row, "candidate", plan)
    with pytest.raises(ValueError, match="different fallback"):
        fallback.check(row, "selected", plan)
    plan.reason = "terminal_clearance"
    with pytest.raises(ValueError, match="different fallback"):
        fallback.check(row, "candidate", plan)
