import numpy as np
import pytest

from . import signals as S, evaluate as E
from .model import KINDS
from .tapes import Tape
from .test_signals import fake, model


def test_calibration_held_fixed_and_counts_every_drive():
    x = S.Evidence.select(fake(8, 10) * 0, "rear")
    zero = np.zeros((8, 10, 3))
    v = zero[..., :2]
    train = zero.copy()
    train[:, -1, 0] = np.arange(1, 9) * 0.01
    cal = E.score(x, v, train, np.ones((8, 10)))
    test = zero.copy()
    test[:, -1, 0] = np.arange(2, 10) * 0.01
    test[:, 0, 1] = -0.5
    test[:, -1, 2] = 2 * np.pi - 0.2
    summary = E.describe(E.score(x, v, test, np.full((8, 10), 0.5)), cal)
    assert summary["fixed"] == dict(radius_m=0.08, covered=7)
    assert summary["scaled"]["covered"] == 3
    assert summary["scaled"]["radius_m"]["mean"] == pytest.approx(0.04)
    assert summary["peak_m"]["mean"] == pytest.approx(0.5)
    assert summary["above_8cm"] == 1
    assert summary["worst_index"] == 7
    assert summary["radians"]["mean"] == pytest.approx(0.2)
    for bad in [np.ones((8, 1)), np.zeros((8, 10)), np.full((8, 10), np.inf)]:
        with pytest.raises(ValueError):
            E.score(x, v, test, bad)
    with pytest.raises(ValueError):
        E.score(x, v, test[0])


def test_paired_error_matches_direct_subtraction_and_sensor_selection():
    ms = {name: model(name) for name in KINDS}
    raw = fake()
    y = np.zeros((*raw.shape[:2], 3))
    ref = {k: E.infer(S.Evidence.select(raw, k), ms, y) for k in S.MODES}
    results = E.condition(Tape(raw, y), ms, ref)
    assert results["n"] == len(y)
    diffs = results["comparison"]["candidate_minus_reference"]
    for k in S.MODES:
        for name in E.METHODS:
            if name == "mixed":
                continue
            d = ref[k]["mixed"].distance - ref[k][name].distance
            assert diffs[k + "_vs_" + name]["mean"] == pytest.approx(d.mean())
    ms["point"] = ms["mixed"]
    with pytest.raises(ValueError):
        E.condition(Tape(raw, y), ms, ref)
