"""The standalone writer and the native ROS action check run in separate environments."""

import pytest

from rover_replay.exchange import (
    PREFIX,
    TOPICS,
    NS,
    Messages,
    definitions,
    export,
    task_records,
)
from rover_replay.exchange_check import Audit
from rover_replay.records import Profile, Journal, digest, parse
from rover_replay.route_trial import run_route
from rover_replay.tape import Tape, inspect_tape


@pytest.fixture(scope="module")
def canceled():
    tape = Tape()
    trial = run_route(211, "cancel", capture=tape)
    raw = tape.data(trial.journal)
    profile = Profile.read()
    journal, ticks = inspect_tape(raw, profile)
    task, witnesses = task_records(
        journal, ticks, parse(tape.lines[0])["task"], profile
    )
    return profile, raw, journal, ticks, task, witnesses


def test_no_inspection_on_divergence(canceled):
    profile, raw, journal, ticks, *_ = canceled
    assert ticks[-1].outcome == "canceled" and ticks[-1].resources == ()
    assert ticks[2].intent.sequence == 2
    with pytest.raises(ValueError, match="journal diverged"):
        inspect_tape(raw.replace(digest(journal).encode(), b"0" * 64), profile)


def test_no_invented_rest():
    tape = Tape()
    trial = run_route(211, "imu", capture=tape)
    profile = Profile.read()
    journal, ticks = inspect_tape(tape.data(trial.journal), profile)
    task, witnesses = task_records(
        journal, ticks, parse(tape.lines[0])["task"], profile
    )
    assert not witnesses and task["result"] is None and ticks[-1].resources


@pytest.mark.parametrize("storage", ["sqlite3", "mcap"])
def test_review_bag(canceled, tmp_path, storage):
    pytest.importorskip("rosbags.rosbag2")
    profile, raw, journal, ticks, task, _ = canceled
    tape = tmp_path / "tape.jsonl"
    tape.write_bytes(raw)
    out = tmp_path / "out"
    result = export(tape, out, profile, storage=storage)
    assert result["ticks"] == len(ticks) and result["outcome"] == "canceled"
    assert result["counts"]["decision"] == len(ticks)
    assert result["counts"]["evidence"] == 1
    assert result["files"]["journal.jsonl"] == digest(journal)
    assert parse((out / "task.json").read_bytes()) == task
    assert set(result["files"]) == {
        "review/metadata.yaml",
        "review/review." + ("db3" if storage == "sqlite3" else "mcap"),
        "task.json",
        "journal.jsonl",
    }


@pytest.fixture(scope="module")
def store():
    pytest.importorskip("rosbags.rosbag2")
    return definitions()


@pytest.mark.parametrize(
    "channel,attr,value,reason",
    [
        ("decision", "source_age_upper_ms", 150, "expired"),
        ("intent", "sequence", 22, "intent"),
        ("mission", "control_mode", "other", "mission"),
        ("mission", "arrival_verified", True, "mission"),
        ("decision", "run_id", "other", "run binding"),
        ("decision", "feedback_confirmed", True, "decision binding"),
        ("feedback", "provenance", 4, "feedback binding"),
        ("feedback", "unit", "rad", "feedback binding"),
        ("feedback", "value", 2.0, "feedback binding"),
        ("evidence", "event_id", "missing", "witness binding"),
    ],
)
def test_cross_check(canceled, store, channel, attr, value, reason):
    profile, _, journal, ticks, task, witnesses = canceled
    audit = Audit(profile, journal)
    messages = Messages(
        store, profile, Journal.check(journal, profile).run, digest(journal), witnesses
    )
    changed = False
    with pytest.raises(ValueError, match=reason):
        for seq, x in enumerate(ticks, 1):
            for name, msg in messages.records(x, seq):
                if not changed and seq >= 3 and channel == name:
                    setattr(msg, attr, value)
                    changed = True
                audit.accept(PREFIX + name, TOPICS[name], x.ms * NS, msg)
        audit.finish(task)
    assert changed


def test_no_gap_or_duplicate(canceled, store):
    profile, _, journal, ticks, task, witnesses = canceled
    messages = Messages(
        store, profile, Journal.check(journal, profile).run, digest(journal), witnesses
    )
    name, msg = next(messages.records(ticks[0], 1))
    for stamp, reason in [(0, "duplicate"), (2 * profile.period_ms * NS, "cadence")]:
        audit = Audit(profile, journal)
        with pytest.raises(ValueError, match=reason):
            audit.accept(PREFIX + name, TOPICS[name], stamp, msg)
            audit.accept(PREFIX + name, TOPICS[name], stamp, msg)


def test_generated_action(canceled):
    pytest.importorskip("rclpy")
    pytest.importorskip("rover_interfaces.action")
    from rover_interfaces.action import ExecuteTask
    from rover_replay.native_exchange import check_action

    transcript = canceled[4]
    result = check_action(ExecuteTask, transcript)
    assert result["parts"] == len(transcript["feedback"]) + 2
