"""Keep displayed geometry and the plotted channels tied to the archive."""

import numpy as np
import pytest

mj = pytest.importorskip("mujoco")
from . import export as E  # noqa: E402 - requires optional MuJoCo


@pytest.fixture(scope="module")
def panel():
    return E.build()


def test_complete_trajectory_contract(panel):
    assert [c["index"] for c in panel["courses"]] == [88, 43, 4, 134]
    for c in panel["courses"]:
        f = c["fixture"]
        assert f["names"][0] == "base_link"
        assert 36 < f["mass"] < 70
        for r in c["runs"]:
            n = len(r["requests"])
            assert n * panel["sampleMs"] == r["duration"]
            assert len(r["route"]) == 83
            assert np.array(r["poses"]).shape == (n + 1, len(f["names"]) * 7)
            assert (
                np.array(r["loads"]).shape
                == np.array(r["torque"]).shape
                == np.array(r["motion"]).shape
                == (n + 1, 6)
            )
            assert np.all(np.diff(np.array(r["motion"])[:, 4]) >= 0)
            assert np.isfinite(np.array(r["poses"])).all()
            times = [x["ms"] for x in r["impacts"]]
            assert times == sorted(set(times))
            assert all(0 <= t <= r["duration"] for t in times)
            assert (
                max((i["n"] for i in r["impacts"]), default=0) == r["contact"]["peak_n"]
            )
            if r["camera"]:
                assert len(set(r["camera"]["receipts"])) == 3
                assert [v["ms"] for v in r["camera"]["views"]] == [8080, 8140, 8200]
                assert bool(r["impacts"]) == r["camera"]["verdict"]["strike"]


def test_decisions_are_distinct(panel):
    ok, fast, slide, rest = [x["runs"] for x in panel["courses"]]
    assert ok[0]["camera"]["verdict"]["success"]
    assert ok[1]["hold"] >= ok[1]["contact"]["first_ms"] > 0
    assert fast[0]["contact"]["observed_ms"] is None
    assert fast[0]["contact"]["first_ms"] is not None
    assert fast[0]["camera"]["verdict"]["incorrect"]
    assert slide[0]["cut"] == 5000 and slide[0]["alarm"] == 4800
    assert slide[0]["contact"]["first_ms"] > slide[0]["cut"] + 1000
    assert not any(s["impacts"] for s in slide[1:])
    assert rest[0]["camera"]["verdict"]["indicated"]
    assert not rest[0]["camera"]["verdict"]["success"]
    assert rest[0]["endpoint"]["maxSpeed"] > 0.025
    assert rest[1]["endpoint"]["maxSpeed"] < 0.025


def rotation(q):
    a = np.empty(9)
    mj.mju_quat2Mat(a, np.roll(q, 1).astype(float))
    return a.reshape(3, 3)


@pytest.mark.parametrize("item", E.read(), ids=["detour", "between", "rest"])
def test_world_geometry_matches_every_solver_primitive(item):
    scene, motor = E.configuration(item)
    runner = E.Recorder(scene, motor)
    first = next(iter(item["branches"].values()))
    raw = runner.simulate(E.expand(first["actions"]))
    model = runner.model
    d = mj.MjData(model)
    spec = E.fixture(model)
    frames = E.poses(model, raw.trace.qpos)
    for i in (0, 19, 100, 201, 283, 371, 410):
        d.qpos[:] = raw.trace.qpos[i]
        mj.mj_fwdPosition(model, d)
        bodies = np.asarray(frames[i]).reshape(-1, 7)
        for j, g in enumerate(spec["parts"], 1):
            b = g["body"]
            v = bodies[b, :3] if b >= 0 else np.zeros(3)
            m = rotation(bodies[b, 3:]) if b >= 0 else np.eye(3)
            np.testing.assert_allclose(v + m @ g["p"], d.geom_xpos[j], atol=4e-6)
            np.testing.assert_allclose(
                m @ rotation(g["q"]), d.geom_xmat[j].reshape(3, 3), atol=6e-6
            )


def test_incomplete_or_overrange_commands_cannot_enter_a_recording():
    for bad in (
        [],
        [[10, 0, 0]],
        [[410, 2.0, 0.0]],
        [[411, 0, 0]],
        [[2, 0, 0], [2, 0, 0], [410, 0, 0]],
        [[410, np.nan, 0]],
    ):
        with pytest.raises(ValueError):
            E.expand(bad)
