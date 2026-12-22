import pytest

from rover_replay.manip.pick_trial import FAULTS, trial
from rover_replay.manip.custody import Assignment
from rover_replay.delivery_trial import replay


@pytest.mark.parametrize("fault", FAULTS)
def test_free_body_evidence(fault):
    pytest.importorskip("mujoco")
    r = trial(362, fault, detail=True)
    if fault == "none":
        assert r["outcome"] == "verified"
        assert r["departed"] and r["carry_clearance_m"] >= 0.04
        assert r["peak_height_m"] >= 0.04 and r["final_error_m"] < 0.01
        assert r["possession"] == "empty"
        assert r["ledger"] == replay(Assignment(**r["ledger"]["order"]), r["inputs"])
        assert not r["unintended_contact"]
        assert all(
            x["observation"]["load_n"] > 1
            for x in r["inputs"]
            if x["action"] == "travel"
        )
    else:
        assert r["injected"] and r["outcome"] == "held"
        assert r["departed"] == (
            fault in ("slip", "drop_video", "stuck", "wrong_sign", "changed")
        )
        if fault == "slip":
            assert r["possession"] == "unknown" and r["reason"] == "unconfirmed_load"


def test_timestep_sensitivity():
    pytest.importorskip("mujoco")
    a, b = (trial(403, dt=dt) for dt in (0.001, 0.002))
    assert a["outcome"] == b["outcome"] == "verified"
    assert abs(a["final_error_m"] - b["final_error_m"]) < 0.002


@pytest.mark.parametrize(
    "invalid",
    [
        dict(dt=0.01),
        dict(mass=0.26),
        dict(friction=-1.0),
        dict(offset=0.22),
        dict(tilt=1.4),
    ],
)
def test_fixture_bounds(invalid):
    with pytest.raises(ValueError):
        trial(1, **invalid)


@pytest.mark.parametrize("dt", [0.002, 0.001])
def test_free_head_clearance_and_reference_tracking(dt):
    pytest.importorskip("mujoco")
    from rover_replay.manip.pick_trial import transfer

    args = (
        14,
        (0.47, 0.06, 0.276),
        0.01,
        0.032,
        0.17,
        0.84,
        (0.47, 0.06, 0.276),
        0.01,
        (0.5, -0.12, 0.276),
    )
    baseline = transfer(*args, dt=dt)
    improved = transfer(*args, dt=dt, speed=True, stabilize=True, stand=0.108)
    assert baseline["outcome"] == "held" and baseline["reason"] == "unconfirmed_load"
    assert baseline["carry_clearance_m"] < 0.04
    assert improved["outcome"] == "verified"
    assert improved["carry_clearance_m"] > 0.04
    assert 0 < improved["peak_roll_nm"]
    assert improved["tracking_rad"] <= 0.012
