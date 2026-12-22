import json
from importlib.resources import files

import pytest

from rover_replay.cli import main, preflight
from rover_replay.clock import ClockMap, Stamp
from rover_replay.executive import Executive, Phase, Proof
from rover_replay.records import Journal, Profile, Run, canonical, parse, seal


P = Profile.read()
RUN = Run("r1", 3, 88, "reviewer", P.sha256)


def test_preflight_deterministic_and_cli(tmp_path, capsys):
    assert len({preflight(P, RUN).data() for _ in range(20)}) == 1
    target = str(tmp_path / "report.jsonl")
    assert main(["preflight", "--output", target]) == 0
    first = capsys.readouterr().out
    assert main(["verify", target]) == 0
    assert capsys.readouterr().out == first


@pytest.mark.parametrize(
    "key,bad",
    [
        ("clock", "wall"),
        ("writers", {"applied": "debug"}),
        ("remap", "/cmd_vel"),
        ("intent_ms", 151),
        ("sink", "device"),
        ("sync_error_ms", 3),
        ("version", True),
        ("period_ms", 20.0),
        ("period_ms", 0),
        ("calibration", "unknown"),
    ],
)
def test_deny_configuration(key, bad):
    cfg = json.loads(
        files("rover_replay").joinpath("profiles", "laptop-v1.json").read_bytes()
    )
    cfg[key] = bad
    with pytest.raises(ValueError):
        Profile.read(canonical(cfg))


def test_closed_records(tmp_path):
    path = tmp_path / "a"
    raw = preflight(P, RUN).data()
    assert seal(path, raw)
    assert not seal(path, raw)
    with pytest.raises(ValueError):
        seal(path, b"different")
    for bad in [
        raw[:-1],
        raw + b"\n",
        raw.replace(b"cancel", b"forged"),
        raw.split(b"\n")[0],
    ]:
        with pytest.raises(ValueError):
            Journal.check(bad, P)
    for s in ['{"id":1,"id":2}', "[NaN]", "[1e999]"]:
        with pytest.raises(ValueError):
            parse(s)
    j = Journal(RUN)
    obj = {"x": [1]}
    a = j.emit(5, "test", "ok", obj)
    obj["x"].append(2)
    assert b"[1,2]" not in j.data()
    for t, refs in [(4, []), (6, [a, a]), (6, ["missing"])]:
        with pytest.raises(ValueError):
            j.emit(t, "test", "fault", {}, refs)
    assert j.emit(6, "test", "next", {}, [a]).endswith("/2")


def test_clock():
    train = [(x + 10**12, x + 10**14 + 3 + x // 5000) for x in range(0, 20000, 5000)]
    hold = [(x + 10**12, x + 10**14 + 3 + x // 5000) for x in (20000, 25000)]
    m = ClockMap.fit(3, train, hold)
    assert m.translate(3, train[1][0]).ms == train[1][1]
    assert 1 <= m.error_ms <= 2
    assert Stamp(3, 10, 2).age(21, 3) == 13
    assert Stamp(3, 10, 2).expires(100) == 108
    for epoch, t in [(2, m.end), (3, m.end + 1), (3, m.base - 1)]:
        with pytest.raises(ValueError):
            m.translate(epoch, t)
    for invalid in [hold[::-1], hold[:1], [(hold[0][0], hold[0][1] + 3), hold[1]]]:
        with pytest.raises(ValueError):
            ClockMap.fit(3, train, invalid)
    with pytest.raises(ValueError):
        Stamp(2, 11).age(10, 2)


def start():
    e = Executive(Journal(RUN))
    g = e.start(0, "a", "post", 200, origin="fixture")
    return e, g


def sample(ms=12, kind="rest", sample_id="s1", task="a", gen=1, epoch=3, valid=True):
    return Proof(task, gen, Stamp(epoch, ms), kind, sample_id, valid)


def test_atomic_exclusion_and_abort():
    e, g = start()
    assert e.permits(0, "a", g)
    for key, kind, origin in [
        ("a", "log", "fixture"),
        ("b", "pickup", "fixture"),
        ("z", "other", "fixture"),
        ("c", "post", "external"),
    ]:
        with pytest.raises(ValueError):
            e.start(0, key, kind, 100, origin=origin)
    assert set(e.locks) == {"base", "front_camera"}
    e.cancel(10, "a")
    assert not e.permits(11, "a", g)
    with pytest.raises(ValueError):
        e.start(11, "b", "pickup", 100, origin="fixture")
    assert e.acknowledge(12, "a", sample()) == Phase.CANCELED
    with pytest.raises(ValueError):
        e.start(13, "a", "post", 100, origin="fixture")
    assert e.start(13, "b", "pickup", 100, origin="fixture") == 2


def test_completion_independent_samples():
    e, _ = start()
    e.verify(10, "a")
    for proof in [
        None,
        sample(9),
        sample(10),
        sample(13),
        sample(epoch=2),
        sample(kind="clearance"),
        sample(task="b"),
        sample(gen=2),
        sample(valid=False),
        sample(11, "clearance", "s1"),
    ]:
        with pytest.raises(ValueError):
            e.acknowledge(12, "a", sample(), proof)
    assert (
        e.acknowledge(12, "a", sample(), sample(11, "clearance", "s2"))
        == Phase.VERIFIED
    )
    assert not e.locks
    Journal.check(e.journal.data(), P)


def test_hold_deadline_and_global_stop():
    e, g = start()
    e.start(1, "b", "log", 1000, origin="fixture")
    assert not e.permits(200, "a", g)
    assert e.tasks["a"].reason == "deadline"
    assert e.acknowledge(201, "a", sample(201)) == Phase.ABORTED
    e.stop(203)
    assert not e.permits(204, "b", 2)
    assert (
        e.acknowledge(205, "b", sample(205, task="b", gen=2, sample_id="s2"))
        == Phase.ABORTED
    )
    with pytest.raises(ValueError):
        e.start(205, "c", "post", 10, origin="fixture")
    with pytest.raises(ValueError):
        e.tick(204)


@pytest.mark.parametrize("kind", ["terrain", "prism"])
def test_benchmark_output_is_one_json_document(kind, tmp_path, capsys, monkeypatch):
    from rover_replay import terrain_trial

    destination = tmp_path / "trial.json"
    if kind == "terrain":
        monkeypatch.setattr(
            terrain_trial,
            "terrain_trial",
            lambda source: dict(routes=[{}], attempted=1),
        )
        params = [str(tmp_path)]
        rows = "routes"
    else:
        params = ["--scenes", "1"]
        rows = "rows"
    assert main([kind, *params, "--output", str(destination)]) == 0
    body = json.loads(destination.read_bytes())
    assert body.pop(rows) and body == json.loads(capsys.readouterr().out)
    assert destination.read_bytes().endswith(b"\n")
