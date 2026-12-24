import io

import numpy as np
import pytest

from rover_replay.records import canonical, digest
from .latency import summary, verify, ARMS, WARMUP


def trial():
    n = 15
    rng = np.random.default_rng(7)
    order = np.array([rng.permutation(len(ARMS)) for _ in range(n + WARMUP)])[WARMUP:]
    duration = np.full_like(order, 2_000_000)
    duration[:, 2::2] = 500_000
    error = np.zeros((n, 3))
    return duration, order, error


def test_timing_audit_requires_order_parity_and_nonzero_duration():
    elapsed, order, error = trial()
    stats = summary(elapsed, order, error, len(elapsed), 7)
    assert stats["native_grid"]["median_paired_speedup"] == 4
    assert stats["numpy_network"]["p99_ms"] == 2.0
    assert stats["native_network"]["p50_ms"] == 0.5
    for times, runs, difference in (
        (elapsed, order[::-1], error),
        (elapsed * 0, order, error),
        (elapsed, order, error + 0.1),
        (elapsed[:-1], order, error),
    ):
        with pytest.raises(ValueError):
            summary(times, runs, difference, len(elapsed), 7)


def test_recompute_without_retiming(tmp_path):
    elapsed, order, error = trial()
    buf = io.BytesIO()
    np.savez(buf, nanoseconds=elapsed, order=order, maximum_error=error)
    raw = buf.getvalue()
    meta = dict(
        scope="offline-seven-plan-host",
        images=len(elapsed),
        seed=7,
        warmup=WARMUP,
        arms=list(ARMS),
        archive=digest(raw),
        summary=summary(elapsed, order, error, len(elapsed), 7),
    )
    (tmp_path / "trials.npz").write_bytes(raw)
    (tmp_path / "report.json").write_bytes(canonical(meta))
    assert verify(tmp_path) == meta
    meta["summary"]["motion"]["maximum_ms"] = 0
    (tmp_path / "report.json").write_bytes(canonical(meta))
    with pytest.raises(ValueError):
        verify(tmp_path)
    (tmp_path / "trials.npz").write_bytes(raw[:100])
    with pytest.raises(ValueError):
        verify(tmp_path)
