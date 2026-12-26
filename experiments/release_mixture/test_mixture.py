from copy import deepcopy
from math import pi
import cv2 as cv
import numpy as np
import pytest

from optical_release import demo, instrument as I
from rover_replay.records import canonical, parse

from . import reader as M, trial as T, score as S, fit


@pytest.fixture(scope="module")
def episode():
    cv.setNumThreads(1)
    limits = T.R.issued()
    bank = M.Empirical.issued()
    row, payload = T.evaluate("matched", 3, T.O.E.Readers.load(), True, limits, bank)
    return row, payload, limits, bank


def test_fresh_starts_and_issued_calibration():
    seeds = [
        T.fixture(k, i, pilot).seed
        for pilot in (True, False)
        for k, n in T.SIZES.items()
        for i in range(12 if pilot else n)
    ]
    assert len(seeds) == len(set(seeds)) == 684
    assert min(seeds) > T.O.PILOT + 4000
    with pytest.raises(ValueError, match="original optical"):
        fit.fit([], "other")
    distro = M.Empirical.issued()
    assert distro.mass.shape == (130,)
    assert np.isclose(distro.mass.sum(), 1.0)


def test_force_draw_and_step_share_only_the_expected_strength(episode):
    row, payload, _, _ = episode
    item, _, _, run, obs, _, _ = payload
    assert I.NEWTON == 4.0
    assert list(obs.force_n) == T.force(item.seed)
    assert 1.0 <= np.linalg.norm(obs.force_n) <= 4.0
    assert obs.timestamps() == [run.sim.ms + t for t in range(320, 401, 20)]
    assert T.magnitude(T.fixture("matched", 4, True).seed) == 0
    assert row["measurements"]["blind"]["truth"]["hit"]


def test_blind_decisions_omit_force_marker_identity_and_truth(episode):
    row, _, limits, model = episode
    changed = deepcopy(row)
    changed["scene"]["seed"] = 1
    v = changed["measurements"]["blind"]
    v.update(
        force_n=None, applied=False, visible=False, truth=None, ledger=None, phase=None
    )
    result = T.freeze(
        changed["plan"]["marker_mm"],
        changed["plan"]["selection"],
        v["jaw"],
        v["view"],
        limits,
        model,
    )
    assert result == row["review"]
    assert result["states"]["shaft_5"] == "confirmed"
    assert result["states"]["jaw_interval"] == "ambiguous"


def test_sealed_results_and_force_vector(episode):
    row, _, limits, model = episode
    T.vector(parse(canonical(row)), "matched", True, limits, model)
    altered = deepcopy(row)
    altered["review"]["states"]["jaw_interval"] = "confirmed"
    with pytest.raises(ValueError, match="blinded review"):
        T.vector(altered, "matched", True, limits, model)
    altered = deepcopy(row)
    altered["measurements"]["blind"]["force_n"] = [0.0] * 3
    with pytest.raises(ValueError, match="disturbance"):
        T.vector(altered, "matched", True, limits, model)


def test_shaft_rotation_and_weighted_thresholds():
    errors = np.array([[1.0, 0.0], [-2.0, 0.0]])
    model = M.Empirical(errors, errors, np.array([0.8, 0.2]))
    pose = dict(xy_mm=[0.0, 4.5], yaw_rad=pi / 2)
    view = dict(status="available", estimates=dict(paired=pose), scale_mm=1.0)
    values = model.predict([0.0, 0.0], view, True)
    assert np.allclose(model.positions(view)["shaft"], [[0, 5.5], [0, 2.5]])
    assert values["position_score"]["shaft"] == 0.2
    assert values["position_score"]["table"] == 1.0
    assert values["decisions"]["table_20"] == "confirmed"
    assert values["decisions"]["shaft_1"] == "withheld"
    view["scale_mm"] = 0.0
    with pytest.raises(ValueError, match="measured pose"):
        model.predict([0, 0], view, True)


def test_missing_gripper_or_invalid_views_withhold(episode):
    row, _, _, model = episode
    v = row["measurements"]["blind"]["view"]
    for evidence, jaw, expected in (
        (None, True, "unavailable"),
        (v, None, "unavailable"),
        (v, False, "jaw_unconfirmed"),
    ):
        data = model.predict([0, 0], evidence, jaw)
        assert set(data["decisions"].values()) == {expected}


def test_decoding_receipts_and_limiting_recorded_estimation(episode, tmp_path):
    row, payload, _, _ = episode
    _, _, _, _, obs, eyes, depth = payload
    slips = row["measurements"]["blind"]["slides"]
    demo.capture(tmp_path, "window", eyes, depth, obs.timestamps(), slips, False)
    out = M.review(tmp_path, row["plan"]["marker_mm"])
    assert out["empirical"]["position_score"] == row["review"]["position_score"]
    p = tmp_path / "capture.json"
    changed = dict(parse(p.read_bytes()), source="recorded")
    p.write_bytes(canonical(changed) + b"\n")
    output = M.review(tmp_path, [0.0, 0.0])
    assert output["empirical"] is output["residuals"] is None
    assert output["optical"]["radius_mm"] is None
    assert output["approval"] is False


def test_threshold_cost_counts_holds_hits_and_false_confirmations(episode):
    row, _, limits, model = episode
    missed = deepcopy(row)
    missed["measurements"]["blind"]["truth"].update(hit=False, distance_mm=5.5)
    held = dict(
        measurements=dict(blind=None),
        review=T.freeze([0.0, 0.0], None, None, None, limits, model),
    )
    data, _ = S.metrics([held, row, missed])
    assert data["starts"] == 3 and data["hits"] == 1
    assert data["methods"]["shaft_5"]["cost"]["5"] == 5
    assert data["methods"]["jaw_interval"]["cost"]["5"] == 1
    assert data["methods"]["never"]["missed"] == 1
    assert S.in_band(missed) and not S.in_band(held)
    assert S.brier([held]) is None
