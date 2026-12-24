from fractions import Fraction
from random import Random

import pytest

from rover_replay.brackets import ClockBrackets


def test_uncertainty_grows_between_samples_even_with_perfect_endpoints():
    end = 10_000_000_000
    origin = 2**60
    clock = ClockBrackets(
        7, [(0, origin, origin), (end, origin + end, origin + end)], rate_ppm=100
    )
    assert clock.interval(7, 0) == (origin, origin)
    assert clock.interval(7, end) == (origin + end,) * 2
    assert clock.interval(7, end // 2) == (
        origin + end // 2 - 500000,
        origin + end // 2 + 500000,
    )
    assert clock.interval(7, 1) == (origin, origin + 2)


def test_both_sides_can_sharpen_an_early_wide_bracket():
    clock = ClockBrackets(1, [(0, 2, 50), (100, 110, 130), (200, 201, 215)], rate_ppm=0)
    assert clock.interval(1, 0) == (10, 15)
    assert clock.interval(1, 150) == (160, 165)
    with pytest.raises(ValueError):
        clock.interval(2, 100)
    with pytest.raises(ValueError):
        clock.interval(1, 201)


@pytest.mark.parametrize(
    "pairs",
    [
        [(0, 0, 1)],
        [(0, 3, 2), (100, 102, 105)],
        [(1000, 1000, 1001), (1000, 1001, 1002)],
        [(1000, 1000, 1001), (0, 1001, 1002)],
        [(0, 0, 0), (100, 100, 150), (200, 201, 202)],
        [(0, False, 0), (100, 100, 100)],
    ],
)
def test_reject_discontinuities(pairs):
    with pytest.raises(ValueError):
        ClockBrackets(1, pairs, rate_ppm=200)


def test_envelope_matches_all_anchors_rational_reference():
    rng = Random(5917)
    for _ in range(25):
        rate = rng.randrange(1, 3000)
        ticks = sorted(rng.sample(range(1_000_000_000), 20))
        anchors = [
            (t, t + 1000 - rng.randrange(900), t + 1000 + rng.randrange(900))
            for t in ticks
        ]
        clock = ClockBrackets(1, anchors, rate_ppm=rate)
        for x in ticks + [rng.randint(ticks[0], ticks[-1]) for _ in range(12)]:
            low = max(
                a + x - t - Fraction(abs(x - t) * rate, 10**6) for t, a, _ in anchors
            )
            high = min(
                b + x - t + Fraction(abs(x - t) * rate, 10**6) for t, _, b in anchors
            )
            assert clock.interval(1, x) == (low // 1, -(-high // 1))
