"""Refuse to replace an accepted interior match with a second spectral peak."""

from __future__ import annotations

from . import features, metric, spectrum, wide


def decide(exposure, checked=None):
    if checked is None:
        checked = wide.confirm(exposure, wide.proposal(exposure))
    if checked.delta is None:
        return checked
    if features.accepted(spectrum.match(metric.grids(exposure))):
        return wide.Check(None, "local_support")
    return checked
