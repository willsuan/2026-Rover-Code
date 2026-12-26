"""No authority from a numeric forecast or a missing option."""

from dataclasses import replace
import math
import numpy as np
import pytest

from contact_study import screen
from rover_replay.records import canonical, digest
from .. import assessment, example, portable, screening
from . import decision as D


def threshold(q=0.2, level=1, n=100):
    return screen.Threshold(level, n, level * (n + 1) // 100, q)


def specimen(kind="student"):
    return D.Gate(kind, threshold(0.45), threshold(), 0.125)


def review():
    p = np.array([[0.2, 0.8, 0.2 - 0.000001, 0.2, 0.01, 0.01, 0.01]])
    y = np.zeros((1, 7, 4, 5))
    y[..., 0] = 1.2
    vote = np.ones((1, 5, 7)) / 7
    search = np.zeros((1, 5, 7))
    f = assessment.Forecast(y, p, vote, search)
    return portable.Review(
        f,
        np.array([True] * 6 + [False]),
        np.array([0.1, 0.1, 0.1, 0.1, 0.45, 0.1, 0.1]),
    )


def table(gate):
    return dict(
        geometry={"1": vars(gate.height)},
        models={
            gate.name: dict(
                levels={"1": vars(gate.strike)},
                radius=dict(
                    q=gate.radius,
                    n=3072,
                    rank=math.ceil(0.9 * 3073),
                    relative=gate.name == "ensemble",
                ),
            )
        },
    )


def test_strict_and_tied_scores_uncertainty_and_monotone_margin():
    x = review()
    t = specimen()
    flags = screening.masks(
        x.forecast, x.strip[None], x.supported[None], table(t), "student", 1
    )
    result = t.apply(x)
    assert result.disposition == "simulation_choices"
    assert result.admitted.tolist() == [False, False, True, False, False, True, False]
    np.testing.assert_array_equal(result.admitted, flags["guarded"][0])
    assert all((a == 2).all() for a in result.selected.values())
    assert (result.radii_m == 0.125).all()
    safer = t.apply(x, margin=True)
    assert all((a == 5).all() for a in safer.selected.values())
    assert np.all(~safer.admitted | result.admitted)
    scaled = replace(x, forecast=replace(x.forecast, scale=np.full((1, 7, 4), 0.25)))
    assert (specimen("ensemble").apply(scaled).radii_m == 0.03125).all()
    with pytest.raises(ValueError, match="family"):
        t.apply(scaled)


def test_three_distinct_holds_are_not_index_seven():
    x = review()
    variants = (
        ("no_image_support", replace(x, supported=np.zeros(7, bool))),
        ("geometry_veto", replace(x, strip=np.ones(7))),
        (
            "risk_veto",
            replace(x, forecast=replace(x.forecast, probability=np.ones((1, 7)))),
        ),
    )
    for name, y in variants:
        record = specimen().apply(y)
        assert record.disposition == name and not record.admitted.any()
        for pred in record.selected.values():
            assert pred.tolist() == [-1] * 5


def test_reject_invalid_threshold_combinations():
    t = specimen()
    with pytest.raises(ValueError):
        replace(t, strike=threshold(level=5))
    with pytest.raises(ValueError):
        replace(t, height=threshold(n=120))
    for q in (float("inf"), -0.1, float("nan")):
        with pytest.raises(ValueError):
            replace(t, radius=q)
    with pytest.raises(ValueError):
        t.apply(review(), margin="yes")
    b = portable.Replay.load()
    with pytest.raises(ValueError):
        D.Trial(b, specimen("small"))
    with pytest.raises(ValueError):
        D.Trial(D.Baseline(b.reader), t)


def test_calibration_matching_names_and_levels(tmp_path):
    path = tmp_path / "thresholds.json"
    video = "3" * 64
    t = specimen()
    fake = dict(
        version="action-calibration-1",
        selection=digest(canonical(dict(primary=portable.PRIMARY, video=video))),
        calibration=dict(
            clean=dict(thresholds=table(t)),
            no_wheels=dict(thresholds=table(specimen("no_wheels"))),
        ),
    )

    def write():
        raw = canonical(fake)
        path.write_bytes(raw)
        return digest(raw)

    key = write()
    assert D.Gate.load(path, key, video, "student") == t
    assert D.Gate.load(path, key, video, "no_wheels") == specimen("no_wheels")
    with pytest.raises(ValueError):
        D.Gate.load(path, key, video, "student", level=True)
    with pytest.raises(ValueError):
        D.Gate.load(path, key, "7" * 64, "student")
    with pytest.raises(ValueError):
        D.Gate.load(path, "0" * 64, video, "student")
    fake["calibration"]["clean"]["thresholds"]["models"]["student"]["radius"]["n"] = 12
    with pytest.raises(ValueError):
        D.Gate.load(path, write(), video, "student")


def test_baseline_includes_no_extra_physical_model():
    b = D.Baseline(portable.Replay.load().reader)
    sample = example.load(15)
    old = b.reader.inspect(**sample)
    review_, result = D.Trial(b, specimen("paired")).evaluate(sample, portable.STAMP)
    np.testing.assert_array_equal(review_.forecast.endpoints[0], old["paired"][:, -1])
    np.testing.assert_array_equal(review_.forecast.probability[0], old["risk"])
    assert list(result.selected) == ["endpoint"]
