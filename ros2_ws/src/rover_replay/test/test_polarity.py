import numpy as np
import pytest

from rover_replay import polarity as P


@pytest.mark.parametrize("mode", P.LOCATIONS)
def test_stream_matches_batch_without_lookahead(mode):
    rng = np.random.default_rng(370)
    u = rng.uniform(-1.0, 1.0, (3, 50, 2))
    z = rng.uniform(-0.5, 2.0, (3, 50, len(P.LOCATIONS[mode])))
    all_blocks = P.compare(mode, u, z)
    for k in (1, 8, 20, 48):
        short = P.compare(mode, u[:, :k], z[:, :k])
        np.testing.assert_array_equal(short.peer, all_blocks.peer[:, :k])
        np.testing.assert_array_equal(short.command, all_blocks.command[:, :k])
    for n in range(3):
        obj = P.Monitor(mode)
        for i in range(50):
            s = obj.observe(i, tuple(u[n, i].tolist()), tuple(z[n, i].tolist()))
            assert s.peer == tuple(all_blocks.peer[n, i])
            assert s.command == tuple(all_blocks.command[n, i])
            assert s.observed == tuple(all_blocks.motion[n, i])


def test_peer_does_not_call_a_side_or_idle_problem():
    u = np.full((1, 15, 2), 0.6)
    w = np.full((1, 15, 6), 4.0)
    w[0, :, :3] *= -1
    a = P.compare("six", u, w)
    assert not a.peer.any()
    assert a.command[0, -1, 0] and not a.command[:, :, 1].any()
    assert not P.compare("six", u, w * 0).flags("either").any()
    w[0, :, 1] *= -1
    b = P.compare("six", u, w)
    assert b.peer[0, 0, 0] and not b.peer[0, 0, 1]
    with pytest.raises(ValueError):
        b.flags("pass")


def test_small_disagreement_must_repeat_and_monitor_is_one_drive_only():
    m = P.Monitor("four")

    def row(i, sgn):
        return m.observe(i, (0.6, 0.6), (0.4, sgn * 0.4, 0.4, 0.4))

    assert not any(row(0, -1).peer)
    assert not any(row(1, 1).peer)
    assert not any(row(2, -1).peer)
    assert row(3, -1).first_peer == 3
    assert row(4, 1).first_peer == 3
    with pytest.raises(ValueError):
        row(6, 1)
    with pytest.raises(ValueError):
        row(5, 1)


def test_inventory_changes_and_impossible_rates_rejected():
    v = np.zeros((1, 3, 2))
    with pytest.raises(ValueError):
        P.compare("four", v, v)
    with pytest.raises(ValueError):
        P.compare("rear", v, v + np.inf)
    with pytest.raises(ValueError):
        P.Monitor("rear").observe(0, (0.0, 0.0), (False, False))
