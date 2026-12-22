import time
import numpy as np
import pytest
import native_timing as timing


def test_host_trial_skips_catchup_bursts():
    assert all(timing.trial(i) for i in (0, 800, 1600, 720000))
    with pytest.raises(ValueError, match="timebases differ"):
        timing.check_clock(lambda: time.monotonic_ns() + 10**9)
    assert timing.collect(time.monotonic_ns() - 10**9, 10, 5).shape == (0, 4)


def test_native_timer():
    pulse = pytest.importorskip("_rover_pulse")
    timing.check_clock(pulse.monotonic_ns)
    assert all(pulse.trial(i) for i in range(0, 720000, 319))
    with pytest.raises(ValueError):
        pulse.collect(0, 10, 1)
    with pytest.raises(ValueError):
        pulse.collect(time.monotonic_ns(), 11, 10)
    with pytest.raises(ValueError):
        pulse.trial(-1)
    x = pulse.collect(time.monotonic_ns() - 10**9, 10, 5)
    assert x.shape == (0, 4) and x.dtype == np.int64
