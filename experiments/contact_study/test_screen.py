import numpy as np
import pytest

from . import screen as s


def test_minimum_among_event_plans_grouped_and_strict():
    score = np.broadcast_to(np.linspace(0.05, 0.95, 99)[:, None], (99, 7)).copy()
    score[:, 0] = 0.0
    score[:, 1:3] = 1.0
    seen = np.ones_like(score, bool)
    event = seen.copy()
    event[:, 0] = False
    level = s.calibrate(score, seen, event, 1)
    assert (level.rank, level.positive_groups, level.value) == (1, 99, 0.05)
    assert level.admitted(score, seen).sum() == 99
    assert level.marginal_bound == 0.01
    seen[0] = False
    level = s.calibrate(score, seen, event, 5)
    assert level.value == score[5, 3] and not level.admitted(score, seen)[0].any()
    event[-1] = False
    small = s.calibrate(score, seen, event, 1)
    assert (small.positive_groups, small.value) == (98, 0.0)
    assert not small.admitted(score, seen).any()


def test_leave_one_scene_out_rank_with_and_without_ties():
    rng = np.random.default_rng(8007)
    for n in (15, 20, 99, 100, 205):
        source = rng.random((n, 7)).astype("f4")
        labels = rng.random((n, 7)) < 0.3
        labels[:, 3] = True
        support = rng.random((n, 7)) < 0.85
        for val in (source, source.round(1)):
            for alpha in s.LEVELS:
                count = 0
                for j in range(n):
                    keep = np.arange(n) != j
                    level = s.calibrate(val[keep], support[keep], labels[keep], alpha)
                    allowed = level.admitted(val[~keep], support[~keep])
                    count += int(np.any(allowed & labels[~keep]))
                assert count <= alpha * n // 100


def test_holds_and_tie_breaking():
    poses = np.zeros((4, 7, 3))
    poses[2, 0] = [1.2, 0, 0]
    valid = np.ones((4, 7), bool)
    valid[0] = False
    valid[2, 0] = False
    valid[3, 3] = False
    choice = s.select(poses, valid)
    np.testing.assert_array_equal(choice.index[:, 0], [-1, 3, 3, 2])
    np.testing.assert_array_equal(choice.retained, [0, 7, 6, 6])
    np.testing.assert_array_equal(choice.held, [True, False, False, False])
    valid[2, 0] = True
    assert s.select(poses, valid).index[2, 0] == 0
    with pytest.raises(ValueError):
        s.select(poses, valid.astype(int))
    with pytest.raises(ValueError):
        s.select(poses * np.nan, valid)


def test_invalid_threshold_or_observations():
    scores = np.zeros((100, 7))
    support = np.ones(scores.shape, bool)
    for wrong in (True, 0, 1.1, 100):
        with pytest.raises(ValueError):
            s.calibrate(scores, support, support, wrong)
    for bad in (
        scores - 1e-8,
        scores / 1.0 + np.nan,
        scores[:, :6],
        scores.astype(int),
    ):
        with pytest.raises(ValueError):
            s.calibrate(bad, support, support, 1)
    for params in ((1, 0, 1, 0.0), (5, 10, 0, 1.0), (1, 99, 1, float("nan"))):
        with pytest.raises(ValueError):
            s.Threshold(*params)
    level = s.calibrate(scores, support, ~support, 5)
    assert level.rank == 0 and not level.admitted(scores, support).any()
