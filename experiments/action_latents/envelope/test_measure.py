"""A geometrically permitted drive can still be vetoed. A veto is final."""

from dataclasses import replace
import numpy as np
import pytest
from . import measure, study, trial
from rover_replay.records import digest


def synthetic(n=200):
    actual = np.zeros((n, 7, 4, 5), np.float32)
    hit = np.zeros((n, 7), bool)
    hit[:, 0] = True
    alarm = np.arange(n, dtype=np.uint8) % 4
    tape = {}
    for sensor, keys in measure.GEOMETRY.items():
        row = tape[sensor] = {k: np.full(hit.shape, 0.2) for k in keys}
        for value in row.values():
            value[:, 0] = 0.8
        row.update(
            state=actual.copy(), risk=np.full(hit.shape, 0.1), support=np.ones_like(hit)
        )
    tape["full"].update(alarm=alarm, disagreement=np.zeros(n))
    data = measure.Bundle(actual, hit, tape)
    table = measure.validate(data.calibrate(), n)
    fixed = {
        k: table["full"]["strip"]
        for k in ("strip", "estimated", "risk", "estimated_risk", "rigid")
    }
    return data, table, fixed


def test_intersections():
    data, table, fixed = synthetic()
    for sensor, w in data.tape.items():
        w["support"][:, 1] = False
        w["risk"][:, 2] = 1
        w["strip"][:, 3] = 1
        w["sweep"][:, 4] = 1
        if sensor == "blind":
            w["command"][:, 5] = 1
            w["rigid"][:, 6] = 1
    report, picks = measure.measure(data, table, fixed, draws=10)
    for key, admitted in picks.items():
        if key.endswith(".admitted"):
            assert not admitted[:, :3].any()
            selected = picks[key.split(".admitted")[0] + ".selected"]
            assert (selected[~admitted.any(1)] == -1).all()
    assert report["full"]["screens"]["sweep"]["plans"] == 800
    assert report["full"]["choices"]["sweep_alarm"]["primary"]["holds"] == 100
    assert report["full"]["choices"]["sweep_strict"]["primary"]["holds"] == 150
    assert np.all(
        picks["blind.sweep_command.admitted"]
        == [False, False, False, True, False, False, True]
    )
    assert np.all(
        picks["blind.strip_rigid.admitted"]
        == [False, False, False, False, True, True, False]
    )


def test_leaks_include_unselected_drives():
    data, table, fixed = synthetic()
    for w in data.tape.values():
        w["sweep"][:, 0] = 0.79
        w["sweep"][:, 1] = table["full"]["sweep"]["value"]
    report, actions = measure.measure(data, table, fixed, draws=6)
    d = report["full"]["choices"]["sweep"]
    assert d["leaks"] == 200 and d["primary"]["strikes"] == 0
    assert not actions["full.sweep.admitted"][:, 1].any()
    assert report["full"]["paired"]["sweep-strip"]["new_leak"] == 200


def test_unobserved_never_admits():
    data, table, fixed = synthetic()
    for w in data.tape.values():
        w["support"][:] = False
    report, actions = measure.measure(data, table, fixed, draws=10)
    for sensor in measure.GEOMETRY:
        assert all(
            r["primary"]["holds"] == 200 for r in report[sensor]["choices"].values()
        )
    assert all(
        (v == -1).all() if k.endswith(".selected") else not v.any()
        for k, v in actions.items()
    )


def test_record_rules(tmp_path):
    data, table, fixed = synthetic(32)
    body = study.selection()
    blob = study.calibrate(body, data, "cal", pilot=True)
    path = tmp_path / "levels.json"
    path.write_bytes(blob)
    assert study.read(path, digest(blob), body, "test", pilot=True) == table
    for sha, key, source, pilot in (
        (digest(blob), body, "cal", True),
        (digest(blob), body, "test", False),
        ("f" * 64, body, "test", True),
        (digest(blob), {}, "test", True),
    ):
        with pytest.raises(ValueError):
            study.read(path, sha, key, source, pilot=pilot)
    with pytest.raises(ValueError):
        measure.validate({"full": table["full"]}, len(data.hit))
    with pytest.raises(ValueError):
        measure.masks(
            data.tape["full"], "full", table["full"], fixed | {"risk": dict(percent=5)}
        )
    with pytest.raises(ValueError):
        replace(data, hit=data.hit[:-1]).check()
    data.tape["full"]["alarm"][0] = 4
    with pytest.raises(ValueError):
        data.check()


@pytest.mark.parametrize("field", ["masked", "blank", "clean", "wrong_view"])
def test_budget_intervention(field):
    a = np.arange(32, dtype="u1")
    raw = dict(
        video=np.tile(a[:, None, None, None, None], (1, 4, 1, 4, 3)),
        disparity=np.tile(a[:, None, None], (1, 1, 4)),
        gyro=a,
        past=a,
        plans=a,
    )
    blind = trial.visual(raw, field)
    full = trial.visual(dict(**raw, encoder=a), field)
    assert "encoder" not in blind
    assert all(np.array_equal(full[k], blind[k]) for k in raw)
    for k in ("gyro", "past", "plans"):
        assert np.array_equal(blind[k], a)
    if field == "wrong_view":
        assert np.array_equal(blind["video"][:, 1, 0, 2, 0], np.roll(a, 1))
    assert np.array_equal(raw["disparity"][:, 0, 2], a)
    with pytest.raises(ValueError):
        trial.visual(raw, "gyro_bias")
