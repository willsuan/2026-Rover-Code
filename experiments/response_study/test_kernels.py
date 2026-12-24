import numpy as np
import pytest
from . import kernels as k


def test_exact_motor_response_including_pending_commands():
    rng = np.random.default_rng(8234)
    grid = k.bank()
    n = len(grid.delay)
    u = rng.uniform(-0.95, 0.95, (n, 32))
    v = rng.uniform(-0.9, 0.9, n)
    initial = v.copy()
    expected = []
    averages = []
    for i in range(30):
        integral = np.zeros(n)
        for j in range(5):
            command = u[
                np.arange(n),
                2 + (5 * i + j - np.rint(grid.delay / 0.02).astype(int)) // 5,
            ]
            decay = np.exp(-0.02 / grid.tau)
            integral += command * 0.02 + (v - command) * grid.tau * (1 - decay)
            v = command + (v - command) * decay
        averages.append(integral / 0.10)
        expected.append(v)
    for w, truth in ((grid.endpoint, expected), (grid.average, averages)):
        actual = w.initial * initial[:, None] + np.einsum("ntp,np->nt", w.control, u)
        np.testing.assert_allclose(
            actual, np.stack(truth, axis=1), rtol=1e-12, atol=3e-14
        )
        for i in range(30):
            assert not w.control[:, i, i + 3 :].any()
        assert not w.control.flags.writeable


def test_response_grid_validation():
    for d, t in ((0.21, 0.1), (-0.05, 0.1), (0.1, 0.0), (0.04, float("inf"))):
        with pytest.raises(ValueError):
            k.filters(np.array([d]), np.array([t]))
