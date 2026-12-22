from __future__ import annotations

import pytest
from rover_replay.mobile import acceleration, trial
from rover_replay.mobile_check import check, verify
from rover_replay.records import Profile, canonical, digest, parse


def test_planar_inertial_terms():
    # A speed ramp and a steady turn about an offset point.
    assert acceleration(0.0, 0.0, 0.02, 0.0, (0.5, 0.1), (0.0, 0.0)) == pytest.approx(
        (1.0, 0.0, 0.0)
    )
    assert acceleration(0.6, 1.0, 0.6, 1.0, (0.5, 0.1), (0.0, 0.0)) == pytest.approx(
        (-0.5, 0.5, 0.0)
    )
    x, y, a = acceleration(0.0, -0.1, 0.0, 0.1, (0.5, 0.2), (0.0, 0.0))
    assert (x, y, a) == pytest.approx((-2.0, 5.0, 10.0))
    assert acceleration(0.0, 1.0, 0.0, 1.0, (0.0, 0.0), (0.3, 0.4)) == pytest.approx(
        (-0.8, 0.6, 0.0)
    )


@pytest.fixture(scope="module")
def trip(tmp_path_factory):
    pytest.importorskip("mujoco")
    p = tmp_path_factory.mktemp("mobile")
    report = trial(211, folder=p)
    assert report["verified"] and report["pickup_departed"] and report["settled"]
    assert report["route"]["verified"] and not report["unsafe"]
    assert report["clearance_m"] >= 0.040
    return p, report


def test_replay_loaded_drive_and_release(trip):
    p, report = trip
    audit = verify(p, Profile.read())
    assert audit == report["audit"] and audit["applied"] > 0
    assert audit["ticks"] == report["route"]["elapsed_ms"] // 20 + 1


@pytest.mark.parametrize(
    "bad",
    [
        "sample",
        "status",
        "clock",
        "impersonation",
        "provenance",
        "early_release",
        "seat",
        "force",
        "extent",
        "pause",
        "version",
    ],
)
def test_independent_cross_checks(trip, bad):
    p, _ = trip
    s = parse((p / "summary.json").read_bytes())
    r = parse((p / "transfer.json").read_bytes())
    data = parse((p / "samples.json").read_bytes())
    raw = (p / "route" / "journal.jsonl").read_bytes()
    if bad == "sample":
        data[80][8] = False
    elif bad == "status":
        s["verified"] = False
    elif bad == "clock":
        data[80][1] += 20
    elif bad == "impersonation":
        s["seed"] += 11
        r["seed"] = s["seed"]
    elif bad == "pause":
        r["pause_ms"] += 300
    elif bad == "extent":
        r["deck_samples_n"].pop()
    elif bad == "force":
        r["deck_samples_n"][0] = s["peak_deck_n"] + 1.0
    elif bad == "version":
        s["seating_profile"] = r["seating_profile"] = "seat-1"
    elif bad == "seat":
        s["seat_m"] = r["seat_m"] = 0.0
    elif bad == "provenance":
        x = next(x for x in r["inputs"] if x["action"] == "travel")
        x["observation"]["stationary_base"] = True
    else:
        x = next(x for x in r["inputs"] if x["action"] == "travel")
        x["action"] = "arrive"
    r["inputs_sha256"] = digest(canonical(r["inputs"]))
    s["samples_sha256"] = digest(canonical(data))
    s["transfer_sha256"] = digest(canonical(r))
    with pytest.raises(ValueError):
        check(s, r, data, raw, Profile.read())


@pytest.mark.parametrize(
    "fault",
    ["pickup_blocked", "silence", "slide", "wrong_sign", "radio", "host_and_load"],
)
def test_no_unqualified_release_after_failure(fault):
    pytest.importorskip("mujoco")
    s, arm, log = trial(211, fault, detail=True)
    assert s["injected"] and not s["unsafe"] and not s["verified"]
    assert s["transfer"] == "held"
    assert all(x["action"] != "release" for x in arm["inputs"])
    if fault == "pickup_blocked":
        assert log == [] and s["route"] is None
    elif fault in ("silence", "slide", "host_and_load"):
        assert s["retention_failed"] and not s["applied_after_loss"]
        assert (
            s["loss_ms"]
            == {"silence": 4080, "slide": 4000, "host_and_load": 3020}[fault]
        )
        assert s["route"]["reason"] == "global_stop"
    elif fault == "wrong_sign":
        assert s["route"]["verified"] and s["reason"] == "destination_sign"
    else:
        assert s["route"]["reason"] == "link_loss"
