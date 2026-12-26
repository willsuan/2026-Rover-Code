"""Withheld right exposures may change their own scores only."""

import numpy as np

from stereo_quality.data import Images
from . import outage
from .test_filter import models
from .test_geometry import plane


def run(model, *, change=None, gap=False):
    stream = []
    for i in range(outage.STEPS + 1):
        pair = plane(2 * i)
        if i == change:
            pair = Images(pair.camera, pair.left, np.zeros_like(pair.right))
        stamp = 200_000 * i + (4_000_000 if gap and i >= 3 else 0)
        stream.append((i, stamp, pair))
    return list(outage.trials(stream, 0, outage.STEPS, model))


def test_hidden_right_exposures_do_not_affect_later_estimates():
    model = models()["temporal"]
    rows = run(model)
    changed = run(model, change=2)
    assert rows[0]["chained"] == rows[0]["direct"]
    assert rows[1]["chained"] != changed[1]["chained"]
    assert rows[2:] == changed[2:]
    assert rows[-1]["chained_coverage"] > 0.5
    assert len(outage.summarize(rows)) == outage.STEPS


def test_expired_outage_carries_the_anchor():
    rows = run(models()["temporal"], gap=True)
    for row in rows[2:]:
        assert row["chained_status"] == row["direct_status"] == "expired"
        assert row["chained"] == row["direct"] == row["carry"]
        assert row["chained_coverage"] == row["direct_coverage"] == 0
