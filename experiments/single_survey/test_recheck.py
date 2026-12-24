"""Near-boundary numerical changes must trigger a full reference prediction."""

from types import SimpleNamespace

import numpy as np
import pytest

from . import recheck as R


@pytest.mark.parametrize(
    "score,expected",
    [
        (0.79999983, True),
        (0.80000060, True),
        (0.80009, True),
        (0.79989, False),
        (0.80011, False),
        (0.0, False),
    ],
)
def test_guard_band(score, expected):
    assert R.borderline(np.array([[0, score, 1]], "f4"), 80) is expected


@pytest.mark.parametrize("score", [np.nan, np.inf, -0.2, 1.2])
def test_invalid_graph_output(score):
    with pytest.raises(ValueError):
        R.borderline(np.array([score]), 80)


def test_recheck_reprojects_original_and_replaces_mask(monkeypatch):
    def patch(level):
        return SimpleNamespace(
            preview=SimpleNamespace(field=np.array([[[0.0]], [[level]]]), reason="ok")
        )

    def network(value):
        return SimpleNamespace(
            threshold=80,
            predict=lambda p: SimpleNamespace(
                raised=np.array([[value >= 0.8]]), risk=np.array([[value]], "f4")
            ),
        )

    methods = SimpleNamespace(
        native=SimpleNamespace(patch=lambda image, rays: patch(0.2)),
        models={"rays": network(0.79999983)},
        compiled={"rays": network(0.80000060)},
    )
    image = np.empty(1)
    seen = []

    def full(x):
        assert x is image
        seen.append(True)
        return patch(0.5)

    monkeypatch.setattr(R.project, "patch", full)
    g = R.predict(methods, "rays", image, always_graph=True)
    assert not seen and g.raised.item() and not g.measured.item() and not g.rechecked
    a = R.predict(methods, "rays", image)
    assert len(seen) == 1 and not a.raised.item() and a.measured.item() and a.rechecked
    methods.compiled["rays"] = network(0.85)
    assert R.fingerprint(R.predict(methods, "rays", image)) == R.fingerprint(g)
    assert len(seen) == 1
    with pytest.raises(ValueError):
        R.predict(methods, "rays", image, reference=True, always_graph=True)


def test_duplicate_or_misordered_timing():
    rows = [
        dict(arm=arm, mode=mode, ns=1, rechecked=(mode == "recheck"), output="f" * 64)
        for batch in R.order(3)
        for arm, mode in batch
    ]
    assert R.stats(rows, 3)["rays_recheck"]["slow"] == 3
    with pytest.raises(ValueError):
        R.stats(rows[:-1], 3)
    rows[0], rows[1] = rows[1], rows[0]
    with pytest.raises(ValueError):
        R.stats(rows, 3)
