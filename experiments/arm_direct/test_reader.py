"""Sensor dependencies, release equivalence and attribution of refusals."""

import sys

import cv2 as cv
import numpy as np
import pytest

from active_grasp import calibrate
from arm_futures import candidates as C
from grasp_revisit import recording as R, trial
from rover_replay.records import canonical

from . import estimate as E, reader


def test_complete_camera_reader_can_run_without_actuator_or_torch(
    monkeypatch, tmp_path
):
    cv.setNumThreads(1)
    monkeypatch.setitem(sys.modules, "torch", None)
    R.fixture(tmp_path, 1283102000, "clear", "empty", "pick")
    result = reader.review(tmp_path, [-3, 5])
    assert result["approval"] is False
    assert result["templates"] >= 1
    assert set(result["choices"]) == set(reader.MODES)
    assert result["choices"]["state"]["radius_mm"] > 0
    assert "history" not in result
    assert canonical(result) == canonical(reader.review(tmp_path, [-3, 5]))


def test_reader_does_not_offer_a_release_for_an_empty_table(tmp_path):
    R.fixture(tmp_path, 1283102001, "clear", "empty", "empty")
    result = reader.review(tmp_path, [0, 0])
    assert result["choices"] == {} and result["templates"] == 0
    assert not result["grip"]["proposed"]


def test_raw_and_short_observations_have_the_same_fallback_state():
    b = E.Readers.load()
    views = calibrate.unpack(trial.Scene(1283102000, "empty", "clear"))
    measured = E.observe(*views, b)
    reference = C.propose(*views, b)
    assert measured.bank == reference.bank and measured.bank
    assert np.array_equal(measured.state, reference.state)
    assert np.array_equal(measured.actions, reference.actions)
    assert not measured.actions.flags.writeable
    assert not measured.obstacles.flags.writeable
    assert not hasattr(measured, "history") and not hasattr(measured, "images")
    state = b.model.predict(measured.state)
    assert np.isfinite(state.offset_mm).all() and state.radius_mm > 0
    for name in ("analytic", "state"):
        exact = reader.choose(measured, [6.0, 5.0], b.model, name)
        extra = reader.choose(
            measured,
            [6.0, 5.0],
            b.model,
            "projected" if name == "state" else "projected_geometry",
        )
        assert extra.error_mm <= exact.error_mm + 1e-7
        assert extra.release.choice == measured.source.choice


def test_only_the_issued_camera_model_and_markers_are_accepted(tmp_path):
    profile = E.Readers.load()
    raw = (E.WEIGHTS / "bias.json").read_bytes()
    (tmp_path / "bias.json").write_bytes(raw + b" ")
    with pytest.raises(ValueError):
        E.StateModel.read(profile.key, tmp_path)
    (tmp_path / "bias.json").write_bytes(raw)
    (tmp_path / "bias.npz").write_bytes(b"incomplete")
    with pytest.raises(ValueError):
        E.StateModel.read(profile.key, tmp_path)
    for bad in ([13.0, 0.0], [True, False], [1, 2, 3], [0, np.inf], [1, np.nan]):
        with pytest.raises(ValueError):
            reader.marker(bad)
    for x in (
        np.zeros(2, np.float32),
        np.ones(22, np.float16),
        np.full(22, 6.0, np.float32),
    ):
        with pytest.raises(ValueError):
            profile.model.predict(x)


def test_scope_and_denominator_for_pre_grip_refusal():
    pytest.importorskip("torch")
    from . import study as S

    interrupted = dict(
        verified=False, mechanical=True, unintended_contact=False, lost=True
    )
    raw = dict(status="interrupted", rollouts=[interrupted])
    obs = dict(projected=dict(error_mm=4.0, radius_mm=1.5))
    row = dict(reference=raw, observed=obs)
    assert S.result(row, "strict") is None
    assert S.result(row, "point") == S.result(row, "projected") == interrupted
    assert S.T.events(*S.applied(row, "strict"))["holds"]
    assert S.T.events(*S.applied(row, "point"))["lost"]
    obs["projected"]["error_mm"] = 5.1
    assert S.withheld(row, "strict") and S.withheld(row, "point")


def test_new_scene_seeds_do_not_overlap_either_prior_marker_test():
    pytest.importorskip("torch")
    from . import study as S

    used = set()
    for pilot in (True, False):
        for part, n in S.T.SIZES.items():
            for i in range(12 if pilot else n):
                a = S.fixture(part, i, pilot)
                b = S.T.fixture(part, i, pilot)
                c = S.trial.fixture(part, i, pilot)
                for item in (a, b, c):
                    assert item.seed not in used
                    used.add(item.seed)
