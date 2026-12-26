"""A camera veto can suppress a review but cannot change one option to another."""

import numpy as np
import pytest

from .. import corpus
from . import consequence as c


def test_intervention_boundary():
    raw = {k: np.arange(32) for k in corpus.OBS if k != "encoder"}
    wrong = c.substitute(raw, "other_depth")
    assert np.array_equal(wrong["disparity"], np.roll(raw["disparity"], 1))
    assert all(raw[k] is wrong[k] for k in raw if k != "disparity")
    both = c.substitute(raw, "whole")
    assert np.array_equal(both["video"], wrong["disparity"])
    for key in ("future", "encoder", "path"):
        with pytest.raises(ValueError):
            c.substitute(raw | {key: np.arange(32)}, "clean")


def test_veto_order_and_rare_denominator():
    hit = np.zeros((64, 7), bool)
    hit[0, 1] = True
    alarm = np.zeros(64, bool)
    alarm[0] = True
    rank = np.ones((64, 5, 7))
    rank[:, :, 1] = 0
    rank[:, :, 2] = 0.1
    row = dict(allowed=np.ones_like(hit), rank=rank, alarm=alarm)
    y = np.zeros((64, 7, 4, 5))
    record, traces = c.report(row, y, hit)
    assert record["before"]["primary"]["strikes"] == 1
    assert record["after"]["primary"]["strikes"] == 0
    assert np.all(traces["before"] == 1)
    assert np.all(traces["after"][0] == -1)
    assert np.all(traces["after"][1:] == 1)
    assert c.verdict(dict(clean=record, other_depth=record))["passes"]
    empty = c.report(row, y, np.zeros_like(hit))[0]
    assert c.verdict(dict(clean=record, other_depth=empty)) == dict(
        removed=0, reduction=None, lost=0, passes=False
    )
