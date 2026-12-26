"""The offline explanation uses only each completed command and angular prefix."""

from __future__ import annotations

import numpy as np
import pytest

from . import belief, predict, screen


def sample(begin=24):
    rng = np.random.default_rng(7101)
    commands = rng.uniform(0.12, 0.82, (82, 2)).astype("f4")
    supported = np.ones(82, bool)
    anchor = begin - 1
    active = np.ones(82, bool)
    raw = rng.uniform(-0.17, 0.17, (82, 3)).astype("f4")
    raw[:, 0] += 0.32
    supported[anchor : anchor + 9] = False
    generated, ok = screen.forecast(
        "conditioned", begin, commands, raw, supported, active
    )
    assert ok
    reported = raw.copy()
    reported[anchor : anchor + 9] = generated
    return dict(
        begin=begin,
        available=supported,
        commands=np.repeat(commands.astype(float), 5, axis=0),
        native=raw,
        forecast=~supported,
        reported=reported,
    )


@pytest.mark.parametrize("begin", [12, 24, 54])
def test_the_grids_are_normalized_and_explain_the_streaming_velocity(begin):
    args = sample(begin)
    doc = belief.explain(**args)
    assert doc["eligible"] and len(doc["updates"]) == 9
    assert doc["anchor_ms"] == (begin - 1) * 100
    grids = doc["grid"]
    assert grids["delay_ms"] == list(range(0, 201, 20))
    assert len(grids["response_ms"]) == 11
    anchor = begin - 1
    left = max(0, anchor - 20)
    req = args["commands"].reshape(82, 5, 2).mean(1)
    h = predict.prefix(req[left:anchor], args["native"][left:anchor])
    model = predict.R.condition(h)
    for k, side in enumerate(("left", "right")):
        weights = np.array(grids[side]["weight"])
        assert weights.shape == (11, 11) and weights.sum() == pytest.approx(1.0)
        assert grids[side]["mean_delay_ms"] == pytest.approx(
            1000 * model.stats[0, k, 0]
        )
        assert grids[side]["mean_response_ms"] == pytest.approx(
            1000 * model.stats[0, k, 2]
        )
    path = model.means(req[None, anchor : anchor + 9])[0]
    for i, z in enumerate(doc["updates"]):
        assert z["ms"] == 100 * (begin + i)
        assert z["identified_mps"] == pytest.approx(path[i].mean(), abs=1e-12)
        assert z["used_mps"] == float(args["reported"][anchor + i, 0])


def test_no_forecast_before_support_and_no_model_rewrite_after_inhibition():
    args = sample()
    ready = belief.explain(**args)
    # Stop after the first three updates and make future inputs unusable.
    args["forecast"][26:] = False
    args["commands"][5 * 26 :] = np.nan
    args["native"][26:] = np.nan
    cut = belief.explain(**args)
    assert cut["updates"] == ready["updates"][:3]
    assert cut["grid"] == ready["grid"]
    args["forecast"][:] = False
    assert belief.explain(**args)["grid"] is None
    args["available"][22] = False
    assert not belief.explain(**args)["eligible"]


def test_export_rejects_a_mismatched_diagnostic_or_stale_reactivation():
    args = sample()
    args["reported"][25, 0] += 0.002
    with pytest.raises(ValueError, match="reproduce"):
        belief.explain(**args)
    args["forecast"][25] = False
    with pytest.raises(ValueError, match="sequence"):
        belief.explain(**args)
