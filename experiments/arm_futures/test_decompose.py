"""The common error of a lift cancels between alternative measurements."""

import numpy as np
import pytest

pytest.importorskip("torch")
from .decompose import decompose


def test_common_translation_never_changes_the_effect_of_a_command():
    rng = np.random.default_rng(1763)
    y = rng.normal(size=(9, 5, 2))
    ok = rng.random(size=(9, 5)) > 0.3
    ok[0, 1:] = False
    ok[-1] = False
    translated = y + [12.0, 5.0]
    translated[~ok] = np.nan
    report = decompose(translated, y, ok)
    assert len(report["total"]) == int((ok.sum(1) > 1).sum())
    assert np.allclose(report["shared"], 169)
    assert np.allclose(report["total"], 169)
    assert np.allclose(report["action"], 0)
    assert np.allclose(report["change"], 0)


def test_pair_identity_matches_direct_measurement_on_each_lift():
    rng = np.random.default_rng(70)
    actual = rng.normal(size=(17, 6, 2))
    predicted = actual + rng.normal(size=actual.shape)
    ok = rng.random(actual.shape[:2]) > 0.4
    data = decompose(predicted, actual, ok)
    values = []
    for mask, delta in zip(ok, predicted - actual, strict=True):
        if mask.sum() >= 2:
            indexes = np.flatnonzero(mask)
            a, b = np.triu_indices(len(indexes), 1)
            e = delta[indexes[a]] - delta[indexes[b]]
            values.append(np.square(e).sum(1).mean())
    assert np.allclose(data["change"], values)
    assert np.allclose(data["action"] + data["shared"], data["total"])
    with pytest.raises(ValueError):
        decompose(predicted, actual, np.zeros_like(ok))
    with pytest.raises(ValueError):
        decompose(predicted, actual[..., 0], ok)
