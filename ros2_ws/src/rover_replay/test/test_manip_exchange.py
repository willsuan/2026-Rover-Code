"""The recorded action is a projection of the logged evidence."""

from copy import deepcopy
import pytest
from rover_replay.manip.pick_trial import trial
from rover_replay.manip_exchange import inspect
from rover_replay.records import Profile, canonical, digest, parse


@pytest.fixture(scope="module")
def capture():
    pytest.importorskip("mujoco")
    return parse(canonical(trial(362, detail=True)))


def test_transfer_inspection(capture):
    rec = inspect(capture, Profile.read())
    assert rec["phase"] == "verified" and rec["placed"] and rec["stationary"]
    assert rec["approval"] is False and not rec["resources"]
    goal = rec["action"]["goal"]
    assert goal["calibration_id"] == capture["calibration_sha256"]
    assert (
        goal["target_observation_id"]
        == capture["ledger"]["events"][0]["observation_sha256"]
    )
    assert rec["action"]["result"]["outcome"] == 1
    assert len(rec["action"]["feedback"]) == len(capture["inputs"])
    assert any(r["fields"]["retention_verified"] for r in rec["action"]["feedback"])
    assert all(r["fields"]["base_stationary"] for r in rec["action"]["feedback"])
    assert [r["kind"] for r in rec["journal"][1:-1]] == [
        "active",
        "verify",
        "rest",
        "placement",
        "verified",
    ]


@pytest.mark.parametrize("why", ["moving", "truncated", "gripper", "out_of_place"])
def test_hold_rechecked_even_if_digest_is_recomputed(capture, why):
    c = deepcopy(capture)
    s = c["hold"][-1]
    if why == "moving":
        s["arm_rad_s"][2] = 0.2
    elif why == "truncated":
        c["hold"].pop()
    elif why == "gripper":
        s["open"] = False
    else:
        s["center_m"][0] = c["destination"][0] + 0.056
        s["center_m"][1] = c["destination"][1]
        s["miss_m"] = 0.056
    c["hold_sha256"] = digest(canonical(c["hold"]))
    r = inspect(c, Profile.read())
    assert r["phase"] == "verify" and r["action"]["result"] is None
    assert "base" in r["resources"] and "arm" in r["resources"]


@pytest.mark.parametrize("fault", ["offset", "slip", "blocked", "stuck", "stale"])
def test_incomplete_transfers_retain_locks(fault):
    pytest.importorskip("mujoco")
    r = inspect(trial(362, fault, detail=True), Profile.read())
    if fault == "blocked":
        assert r["phase"] == "blocked" and not r["resources"] and r["action"] is None
    else:
        assert r["phase"] == "canceling" and "load" in r["resources"]
        assert r["action"]["result"] is None


@pytest.mark.parametrize(
    "bad",
    [
        "time",
        "profile",
        "base",
        "tip",
        "ledger",
        "feedback",
        "stop",
        "status",
        "witness",
    ],
)
def test_inconsistent_inputs_do_not_become_a_result(capture, bad):
    c = deepcopy(capture)
    if bad == "time":
        c["hold"][-1]["ms"] += 1
    elif bad == "profile":
        c["survey_csv"] += "x"
    elif bad == "base":
        next(x for x in c["inputs"] if x["action"] == "travel")["observation"][
            "stationary_base"
        ] = False
    elif bad == "tip":
        c["inputs"][-1]["observation"]["tip_clear"] = False
    elif bad == "ledger":
        c["ledger"]["events"][1]["possession"] = "retained"
    elif bad == "feedback":
        c["trace"][-1][5] += 0.2
    elif bad == "stop":
        c["stop_event"] = dict(ms=c["elapsed_ms"], reason="tracking")
    elif bad == "status":
        c["outcome"] = "held"
    else:
        c["unintended_contact"] = True
    for key in ("inputs", "ledger", "hold"):
        c[key + "_sha256"] = digest(canonical(c[key]))
    with pytest.raises(ValueError):
        inspect(c, Profile.read())
