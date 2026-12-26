"""Plateau, threshold, timing, glare and pairing checks for the offline review."""

from copy import deepcopy

import numpy as np
import pytest

from keyframe_motion.test_edges import view
from . import comparison as B, glare, matched, panels, radius, timing


def test_error_units_and_false_certainty():
    d = np.zeros((8, radius.STEPS, 2))
    d[:, :, 0] = 0.080
    d[0, :, 1] = 0.32
    d[1, ::2, 1] = 0.04
    d[1, -1, 1] = 0.08
    r = {k: np.full(d.shape[:2], 0.080) for k in radius.METHODS}
    groups = {"hard": np.arange(8).reshape(2, 4)}
    score = B.summarize(d, ["targeted", "choice"], "choice", groups, r)["hard"]
    assert (score["motions"], score["views"]) == (2, 8)
    chosen = score["scores"]["choice"]
    assert chosen["mean_m"] == 0.05
    assert chosen["p95_m"] == pytest.approx(0.095)
    assert chosen["worst_m"] == 0.32
    assert chosen["end_difference_m"]["mean"] == pytest.approx(-0.030)
    assert chosen["between_m"] == pytest.approx(0.045)
    assert chosen["beyond_mm"]["80"] == dict(views=1, motions=1, new=1, removed=0)
    a = score["radii"]["recurrent"]
    assert (a["simultaneous"], a["narrow_miss"], a["end_narrow_miss"]) == (1, 50, 1)
    d[0, 9, 0] = np.nan
    with pytest.raises(ValueError):
        B.summarize(d, ["targeted", "choice"], "choice", groups, r)


def test_all_accuracy_conditions_are_conjunctive():
    entry = dict(
        motions=100,
        scores={
            "choice": {
                "end_difference_m": {"interval95": [-0.003, -0.0001], "mean": -0.001},
                "path_difference_m": {"mean": 0.002},
            }
        },
        radii={
            k: dict(simultaneous=95, mean_m=0.02 if k == "recurrent" else 0.03)
            for k in radius.METHODS
        },
    )
    names = (*B.MAIN, *B.SHIFTS, "hard_gap")
    report = {k: deepcopy(entry) for k in names}
    assert all(
        B.decision(report, "choice")[k] for k in ("accuracy_pass", "radius_pass")
    )
    report["hard_gap"]["radii"]["recurrent"]["simultaneous"] = 94
    report["random_raised"]["scores"]["choice"]["end_difference_m"]["mean"] = 0.0051
    assert B.decision(report, "choice")["mount_limitations"] == ["random_raised"]
    assert not B.decision(report, "choice")["radius_pass"]
    for group in B.MAIN:
        separate = deepcopy(report)
        separate[group]["scores"]["choice"]["path_difference_m"]["mean"] += 1e-6
        assert not B.decision(separate, "choice")["accuracy_pass"]
    report["hard"]["scores"]["choice"]["end_difference_m"]["interval95"][1] = 0.0
    assert not B.decision(report, "choice")["accuracy_pass"]


@pytest.mark.parametrize(
    "pilot,glare,n",
    [(True, False, 90), (True, True, 18), (False, False, 384), (False, True, 384)],
)
def test_predeclared_indices(pilot, glare, n):
    sample = {k: matched.sample(k, pilot, glare=glare) for k in panels.TEST}
    assert sum(len(set(r)) for r in sample.values()) == n
    if not pilot:
        assert sample["ordinary0"] == tuple(range(64) if glare else range(0, 256, 16))
        if glare:
            assert not sample["test0-bands"]
        else:
            assert sample["test2-raised"] == (0, 16, 32, 48, 64, 80, 96, 112)


def test_saturation_keeps_observation_pairs_and_missing_rows():
    pair = view()
    saved = glare.stamps([pair])
    assert glare.saturate(None, 25) is None
    assert glare.saturate(pair, 0) is pair and glare.saturate(pair, 50) is pair
    perturbed = glare.saturate(pair, 25)
    assert glare.stamps([pair]) == saved
    assert glare.stamps([perturbed])["clipped"] > saved["clipped"]
    assert perturbed.left[81, 96] == perturbed.right[81, 96] == 255
    with pytest.raises(ValueError):
        glare.saturate(pair, -1)


def test_elapsed_timings_keep_positions_and_alternate():
    p = np.full((50, 3), 0.4)
    assert timing.check(p, p)["worst"] == 0.0
    with pytest.raises(ValueError):
        timing.check(p, p * np.nan)
    with pytest.raises(ValueError):
        timing.check(p, p[:-1])
    for k in range(8):
        assert (
            timing.order(k, True)
            == timing.order(k, False)[::-1]
            == timing.order(k + 1, False)
        )
    a = [("initial", 1000)] + [("x", 12000000)] * 50
    b = [("initial", 1000)] + [("x", 1000000)] * 49 + [("x", 105000000)]
    result = timing.summarize([{"targeted": a, "selected": b}])
    assert result["lower"]
    assert result["methods"]["selected"]["updates"]["at100"] == 1
    with pytest.raises(ValueError):
        timing.summarize([{"targeted": a, "selected": b[:-1]}])


def test_two_distinct_passes_must_reverse_order_and_recompute_results():
    from . import verdict

    def test_pass(reverse):
        raw = [
            {
                k: [("initial", 100)] + [("update", 200 + i)] * 50
                for i, k in enumerate(timing.earlier.METHODS)
            }
            for _ in range(2)
        ]
        return dict(
            positions="same",
            pilot=True,
            numpy="test",
            machine="local",
            python="test",
            parallel={"reported": 1},
            reversed=reverse,
            first=[timing.order(i, reverse)[0] for i in range(2)],
            ns=raw,
            summary=timing.summarize(raw),
        )

    a, b = test_pass(False), test_pass(True)
    assert not verdict.paired(a, b, "same", 2, True)[0]["lower"]
    for second in (
        a,
        dict(b, first=a["first"]),
        dict(b, positions="changed"),
        dict(b, ns=b["ns"][:1]),
        dict(b, summary={}),
        dict(b, machine="other"),
    ):
        with pytest.raises(ValueError):
            verdict.paired(a, second, "same", 2, True)
