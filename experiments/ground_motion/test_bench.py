"""Check matched timing, order and numerical drift detection."""

from collections import Counter
import numpy as np
import pytest
from . import bench as B


def test_order_balances_neighbors_and_position():
    rows = [B.order(i) for i in range(4)]
    assert all(set(k) == set(B.METHODS) for k in rows)
    assert all(set(k) == set(B.METHODS) for k in zip(*rows))
    pairs = Counter(k for x in rows for k in zip(x, x[1:]))
    assert len(pairs) == 12 and max(pairs.values()) == 1
    assert B.order(4) == B.order(0)


@pytest.mark.parametrize("key", (*B.METRICS, "available"))
def test_mismatch(key):
    data = {k: np.ones(5) for k in (*B.METRICS, "available")}
    assert not any(B.compare(data, data).values())
    for bad in (np.zeros(5), np.ones((1, 5)), np.full(5, np.nan)):
        with pytest.raises(ValueError):
            B.compare(data, {**data, key: bad})


def test_paired_speed():
    group = {k: [1_000_000, 20_000_000, 100_000_000] for k in B.METHODS}
    group["native"] = [500_000, 5_000_000, 50_000_000]
    report = B.summarize({"paired": group})["paired"]
    assert report["mono"]["over_20ms"] == 2
    assert report["mono"]["over_100ms"] == 1
    assert report["reference_ms_over_native_ms"]["median"] == 2.0
    for bad in ([1, 2], [0, 1, 2], [-20, 2, 2]):
        with pytest.raises(ValueError):
            B.summarize({"gap": {**group, "native": bad}})
