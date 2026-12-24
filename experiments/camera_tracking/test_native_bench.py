"""Check independent planner runs and matched-forecast comparisons."""

from collections import defaultdict
from dataclasses import replace

import numpy as np
import pytest
from . import native_bench as N, test_bench as fixtures


def test_variants_order_and_clock():
    sequence = [N.order(i) for i in range(10)]
    for col in zip(*sequence, strict=True):
        for name in N.ARMS:
            assert col.count(name) == 2
    with pytest.raises(ValueError):
        N.timing(dict.fromkeys(N.ARMS, [0]), [{"step": 0}])


@pytest.mark.parametrize("at", (0, 26, 44, 62, 70))
def test_trace_distinguishes_selected_and_matched_plans(at):
    pytest.importorskip("_camera_response")
    models = N.model_bank()
    case = fixtures.make_case(at)
    times = defaultdict(list)
    data = N.measure(case, models, times, 2)
    records = [dict(step=at, outputs=data)]
    assert data["reference"]["identical"] and data["reference"]["reference_gap"] == 0.0
    assert data["standard"]["steps"] == 960 and data["rational"]["steps"] == 960
    assert all(
        0 < data[k]["steps"] < 960 for k in ("standard_shared", "rational_shared")
    )
    for k, v in N.describe(records).items():
        assert not v["matched_material"]
        assert v["steps"] > 0
        assert N.timing(times, records)[k]["all"]["n"] == 1


def test_changed_answer_does_not_verify():
    case = fixtures.make_case(26)
    ref = N.profile.load()
    answer = N.decision(case, ref)
    with pytest.raises(ValueError):
        N.trace(case, ref, replace(answer, objective=10.0 + answer.objective))
    bad = answer.requests.copy()
    bad[-1] += 1.0e-4
    with pytest.raises(ValueError):
        N.trace(case, ref, replace(answer, requests=bad))
    reader = N.Trace(ref)
    h = case.query().history
    reader.condition(h)
    with pytest.raises(ValueError):
        reader.condition(h)


def test_separate_position_and_heading_peaks():
    z = np.zeros((10, 20, 3))
    x = z.copy()
    x[0, 1, :2] = [0.003, 0.004]
    x[1, 0, 2] = 0.02
    assert N.differences(x, z) == pytest.approx((0.005, 0.02))
