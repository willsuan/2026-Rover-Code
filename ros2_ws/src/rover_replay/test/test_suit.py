from dataclasses import replace
import pytest
from rover_replay.clock import Stamp
from rover_replay.suit import Suit, Reading, Signal
from rover_replay.suit_trial import FAULTS, trial
from rover_replay.suit_sign import SignReader, render, matches


def example(ms=100, seq=1):
    return Reading(
        Stamp(1, ms), seq, "A", 5.0, 0.06, True, True, True, True, True, True, True
    )


@pytest.mark.parametrize("channel", ("device", "sign"))
def test_only_follow_can_use_sign(channel):
    r = trial(901, channel=channel, detail=True)
    assert r["phase"] == "verified"
    assert r["custody"] == "verified" and r["possession"] == "empty"
    signals = [s["signal"] for s in r["accepted"]]
    assert [s["verb"] for s in signals] == ["follow", "stay", "fetch", "come", "give"]
    assert [s["channel"] for s in signals] == [channel] + ["device"] * 4
    assert [s[1] for s in r["shadow"]] == ["gesture", "speech"]
    assert all(1.8 <= x <= 3 for x in r["endpoints_m"].values())
    assert all(s["distance_m"] >= 20.0 for s in r["accepted"][2:4])
    assert not r["prohibited_motion"] and r["stay_drift_m"] < 0.005
    assert r["trace"][-1]["virtual_speed"] == 0.0
    assert not any(
        x["virtual_speed"]
        for x in r["trace"]
        if x["phase"] in ("giving", "staying", "await_come", "fetching")
    )


@pytest.mark.parametrize("fault", FAULTS[1:])
def test_negative_episodes(fault):
    r = trial(829, fault)
    assert r["phase"] == "held" and r["injected"]
    assert r["custody"] != "verified" and not r["prohibited_motion"]
    assert all(s["signal"]["subject"] == "fixture-A" for s in r["accepted"])


@pytest.mark.parametrize("variant", ["other", "reversed", "missing", "extra", "empty"])
def test_practice_card_must_be_unambiguous(variant):
    assert not matches(render(8, 200, 6, 2.4, variant=variant).data)


def test_no_stale_sign_or_repeated_frame():
    r = SignReader("run", "person", 1)
    frame = render(11, 120, 1, 2.5)
    assert not r.observe(120, frame)
    assert not r.observe(140, frame)
    assert not r.observe(160, render(11, 160, 2, 2.5))
    assert not r.observe(200, replace(frame, stamp=Stamp(2, 190)))
    assert not r.observe(240, render(11, 240, 4, 2.5))
    assert not r.observe(280, render(11, 280, 5, 2.5))
    assert r.observe(320, render(11, 320, 6, 2.5)).confirmations == 3
    assert not r.observe(360, render(11, 360, 7, 2.5))


def test_expiry_without_input_and_no_reconnect():
    s = Suit("run", 1, "A")
    assert s.update(100, example()) > 0.0
    assert s.tick(179) > 0.0
    assert s.tick(180) == 0.0
    assert s.update(200, example(200, 2)) == 0.0 and s.phase == "held"


@pytest.mark.parametrize("field", ["camera", "linked", "audio", "clear", "unique"])
def test_malformed_flags_do_not_count(field):
    s = Suit("run", 1, "A")
    assert s.update(100, replace(example(), **{field: 1})) == 0.0
    assert s.phase == "held"


def test_speech_does_not_move_the_sequence():
    s = Suit("run", 1, "A")
    for i in range(1, 15):
        x = replace(example(i * 40, i), distance_m=2.2)
        s.update(i * 40, x)
    assert s.phase == "await_follow"
    signal = Signal(Stamp(1, 600), 1, "A", "follow", "speech", "run")
    assert s.update(600, replace(example(600, 15), distance_m=2.2), signal) == 0.0
    assert s.phase == "await_follow" and not s.accepted
