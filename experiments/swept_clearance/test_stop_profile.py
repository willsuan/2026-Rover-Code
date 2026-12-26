"""The delay probe changes one physical parameter and preserves the registered cuts."""

import csv
from dataclasses import asdict
from types import SimpleNamespace

import pytest

pytest.importorskip("mujoco")
pytest.importorskip("_swept_clearance")

from rover_dynamics.run import Motor
from . import ledger, stop_example, stop_profile


def test_probe_perturbs_only_the_relevant_obstacle_or_mechanical_parameter():
    course, _ = stop_example.reconstruct(stop_example.load(road="D/172")["simulator"])
    tape = SimpleNamespace(scene=course.ground, motor=Motor(**course.motor))
    variants = list(stop_profile.variants(tape, 1))
    assert len(variants) == 11
    for name, scene, motor in variants:
        expected = name.split("_")[0]
        if expected in ("height", "y"):
            assert scene.patches[0] == tape.scene.patches[0]
            actual = asdict(scene.patches[1])
            original = asdict(tape.scene.patches[1])
            assert [k for k, v in actual.items() if original[k] != v] == [expected]
            assert motor == tape.motor
        elif expected in ("response", "delay"):
            assert scene == tape.scene
            field = "response_s" if expected == "response" else "delay"
            assert getattr(motor, field) != getattr(tape.motor, field)
        elif expected == "payload":
            assert abs(scene.payload_kg - tape.scene.payload_kg) == pytest.approx(2.0)
            assert motor == tape.motor
        else:
            assert name == "baseline" and scene == tape.scene and motor == tape.motor


def test_profile_disallows_relabeling_a_registered_intervention():
    original = {"first_ms": None}
    ref = {"original": original, "branches": {2400: {"first_ms": 3558}}}
    trial = {"original": original, "runs": [{"cut_ms": 2400, "first_ms": None}]}
    with pytest.raises(ValueError, match="different registered"):
        stop_profile.check(trial, ref)


def test_saved_grid_keeps_every_delay_and_contact_from_the_original_trials():
    with stop_profile.FILE.open(newline="") as stream:
        rows = list(csv.DictReader(stream))
    assert len(rows) == 2 * 3 * 11
    outcomes = ledger.read((ledger.HERE / ledger.CSV).read_bytes())
    for road in ("B/129", "D/172"):
        data = [r for r in rows if r["road"] == road]
        assert len({(r["step_ms"], r["change"]) for r in data}) == 33
        times = [f"delay_{t}_ms" for t in range(0, 601, 20)]
        for row in data:
            assert 0 <= int(row["scan_sha256"], 16) < 2**256
            assert row["step_ms"] in ("1", "2", "4")
            for k in ("original_ms", *times):
                if row[k]:
                    assert 0 <= int(row[k]) <= 8200
                    assert int(row[k]) % int(row["step_ms"]) == 0
        base = next(
            r for r in data if r["step_ms"] == "2" and r["change"] == "baseline"
        )
        block, index = road.split("/")
        registered = outcomes[block][int(index)]
        assert base["alarm_ms"] == registered["candidate_twist_ms"]
        assert base["original_ms"] == registered["candidate_hit_ms"]
        for d in (0, 100, 200, 400):
            recorded = registered[f"candidate_stop_delay_{d}_hit_ms"]
            assert (base[f"delay_{d}_ms"] or "-1") == recorded
