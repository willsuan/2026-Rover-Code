"""Exercise the bundled inference model against the original trained network."""

import builtins
import copy
from pathlib import Path

import numpy as np
import pytest
import torch

from . import capture, fit, portable as cpu, table


@pytest.fixture(scope="module")
def record():
    return capture.generate("dev", 1, native=False).observation


@pytest.fixture(scope="module")
def predictor():
    return cpu.Replay.load()


def test_checked_weight_identity_and_memory(predictor, tmp_path):
    model = predictor.members[0]
    assert sum(x.nbytes for x in model.weights.values()) == 4 * (45365 + 17)
    assert not any(key.startswith("teacher.") for key in model.weights)
    folder = tmp_path / "student"
    folder.mkdir()
    (folder / "selection.json").write_bytes(b"{}")
    with pytest.raises(ValueError, match="changed fit"):
        cpu.Predictor.load(tmp_path)
    (folder / "selection.json").write_bytes(
        (Path(cpu.ROOT) / "models/student/selection.json").read_bytes()
    )
    (folder / "weights.npz").write_bytes(b"changed")
    with pytest.raises(ValueError, match="parameters"):
        cpu.Predictor.load(tmp_path)
    with pytest.raises(ValueError):
        cpu.Predictor.load(tmp_path, "hybrid")


def test_portable_output_matches_pytorch_without_teacher_inputs(predictor, record):
    net, _, _, _ = fit.load(
        cpu.ROOT / "models", "student", expected=cpu.source_id("student")
    )
    blank = dict(record, disparity=np.zeros_like(record["disparity"]))
    for sample in (record, blank):
        row = predictor.reader.inspect(**sample)
        x = table.control({k: v[None] for k, v in row.items()})
        with torch.no_grad():
            reference = net(x, fit.goals("cpu"))
        result = predictor.inspect(sample, cpu.STAMP)
        actual = result.forecast
        expected = dict(
            state=reference["physical"],
            probability=reference["logit"].double().sigmoid(),
            policy=reference["direct"].softmax(-1),
            search=reference["cost"],
        )
        for name, v in expected.items():
            np.testing.assert_allclose(
                getattr(actual, name), v.numpy(), rtol=1.0e-5, atol=2.0e-5
            )
        if sample is blank:
            assert not result.supported.any()


def test_invalid_history_bad_schedule_and_label_contamination(predictor, record):
    for key in cpu.STAMP:
        changed = copy.deepcopy(cpu.STAMP)
        if isinstance(changed[key], list):
            changed[key][1] += 1
        else:
            changed[key] -= 20
        with pytest.raises(ValueError, match="clock"):
            predictor.inspect(record, changed)
    for name in cpu.FIELDS:
        with pytest.raises(ValueError):
            predictor.inspect({k: v for k, v in record.items() if k != name}, cpu.STAMP)
    bad = record["plans"].copy()
    bad[1, 19, 0] -= 0.001
    for k in [
        dict(first_ms=np.zeros(7)),
        dict(plans=record["plans"][::-1]),
        dict(plans=bad),
        dict(plans=np.zeros_like(bad)),
        dict(gyro=record["gyro"] * np.nan),
    ]:
        with pytest.raises(ValueError):
            predictor.inspect({**record, **k}, cpu.STAMP)


def test_replay_needs_no_training_or_simulation_runtime(record, monkeypatch):
    original = builtins.__import__

    def guarded(name, *args, **kwargs):
        if name.split(".")[0] in {
            "torch",
            "mujoco",
            "transformers",
            "onnx",
            "onnxruntime",
        }:
            raise AssertionError("unexpected inference import")
        return original(name, *args, **kwargs)

    monkeypatch.setattr(builtins, "__import__", guarded)
    replay = cpu.Replay.load()
    replay.inspect(record, cpu.STAMP)


def test_sensor_only_examples_show_a_false_alarm_and_a_missed_strike():
    from . import example

    assert set(example.load(15)) == set(cpu.FIELDS)
    assert set(example.load(0)) == set(cpu.FIELDS)
    visible = example.sample(15)
    assert visible["origin"] == "synthetic" and not visible["approval"]
    np.testing.assert_allclose(
        visible["strike_probability"][2:5], [0.632, 0.926, 0.574], atol=0.001
    )
    assert example.sample(0)["strike_probability"][5] < 0.003
    with pytest.raises(ValueError):
        example.load(1)
