import numpy as np
import pytest

from rover_replay import direction_check as C


@pytest.mark.parametrize("layout", C.LOCATIONS)
def test_streaming_and_prefix_batch_are_identical(layout):
    rng = np.random.default_rng(273)
    u = rng.uniform(-1, 1, size=(1, 20, 2))
    u[:, :10] = abs(u[:, :10])
    w = rng.normal(size=(1, 20, len(C.LOCATIONS[layout])))
    a, b = C.compare(layout, u, w)
    flags = a.flags("either") | b
    receiver = C.Monitor(layout)
    for i in range(20):
        actual = receiver.observe(i, tuple(u[0, i].tolist()), tuple(w[0, i].tolist()))
        assert actual.onset == tuple(b[0, i].tolist())
        assert actual.conflict == flags[0, : i + 1].any()
        if actual.conflict:
            assert actual.first == np.flatnonzero(flags[0].any(1))[0]


def test_reversal_retires_unilateral_sign_assumption():
    m = C.Monitor("rear")
    assert m.observe(0, (0.4, -0.4), (1.0, -1.0)).first is None
    assert m.observe(1, (-0.1, -0.4), (1.0, -1.0)).first is None
    z = m.observe(2, (0.4, -0.4), (-2.0, -1.0))
    assert not any(z.onset)
    z = m.observe(3, (0.4, -0.4), (-2.0, 2.0))
    assert z.onset == (False, True)
    assert z.first == 3
    assert m.observe(4, (0.4, -0.4), (2.0, -2.0)).first == 3


def test_no_directional_claim_from_zero():
    m = C.Monitor("four")
    assert m.observe(0, (0.0, 0.0), (-1.0, -1.0, 0.8, 0.8)).first is None
    assert m.observe(1, (0.4, 0.4), (0.0, 0.0, 0.0, 0.0)).first is None
    assert m.observe(2, (0.4, 0.4), (-1.0, -1.0, 0.8, 0.8)).first == 2
