"""Proper scoring and separation between model choice and reserved panels."""

import itertools

import numpy as np
import pytest
import torch

from rover_replay.records import canonical, digest
from . import joint_train, joint, sample, distances, study, joint_study as compare
from .test_joint import prepared


def test_crps_matches_all_distinct_unordered_pairs():
    torch.manual_seed(123)
    for n in (1, 2, 8):
        x = 210 + torch.randn(n, 3, 7, 4, dtype=torch.double)
        truth = torch.full(x.shape[1:], 210)
        subtract = 0
        if n > 1:
            subtract = sum((a - b).abs() for a, b in itertools.combinations(x, 2)) / (
                n * (n - 1)
            )
        expected = (x - truth).abs().mean(0) - subtract
        torch.testing.assert_close(compare.crps(x, truth), expected)
        torch.testing.assert_close(compare.crps(x.flip(0), truth), expected)
        torch.testing.assert_close(
            compare.crps(truth.double()[None], truth),
            torch.zeros_like(truth, dtype=torch.double),
        )
    with pytest.raises(ValueError, match="dimensions"):
        compare.crps(x[:0], truth)


def test_shared_controls_and_score_replay():
    data, base, model = prepared()
    model.calibrate(joint.training_matrix(base, model, data))
    original = sample.predict(
        base, data.observed, sample.shared(0, len(data)), steps=(8,), controls=False
    )
    rows, errors, preview, time = compare.evaluate(base, model, data)
    for key in ("gaussian", "mean", "flow_8"):
        expected = distances.scores(original[key], data.targets)
        assert np.array_equal(rows[key][:, : len(distances.STATS)], expected)
    assert set(rows) == set(compare.NAMES) == set(errors)
    assert max(errors.values()) <= 0.002
    assert set(time) == {"sample", "score"}
    assert preview["samples"].shape == (8, len(data), 7, 4, 15, 24, 3)
    assert preview["measured"].tobytes() == data.targets.numpy().tobytes()
    np.testing.assert_allclose(
        rows["pooled"][:, compare.FIELDS.index("retrieval")], 1 / 7
    )
    np.testing.assert_allclose(
        rows["mean"][:, compare.FIELDS.index("brightness_crps")],
        rows["mean"][:, compare.FIELDS.index("mean_color_error")],
        atol=2e-5,
    )
    assert compare.describe(rows, eligible=False)["passes"] is None
    with pytest.raises(ValueError, match="missing camera"):
        compare.describe({"mean": rows["mean"]}, eligible=True)


def test_decision_requires_both_metrics_and_controls():
    m = {k: np.ones((7, len(compare.FIELDS))) for k in compare.NAMES}

    def set_field(key, name, x):
        m[key][:, compare.FIELDS.index(name)] = x

    for key in ("energy", "brightness_crps"):
        set_field("combined", key, 0.5)
    set_field("combined", "inside", 7 / 9)
    assert compare.describe(m, eligible=True)["passes"]
    set_field("flow_8", "brightness_crps", 0.5)
    set_field("combined", "retrieval", 0.989)
    checks = compare.describe(m, eligible=True)["checks"]
    assert not checks["flow_8_brightness_crps"] and not checks["retrieval"]
    assert not compare.describe(m, eligible=True)["passes"]
    m["covariance"][0][0] = np.nan
    with pytest.raises(ValueError, match="incomplete"):
        compare.describe(m, eligible=True)


def test_no_reselection_or_pilot_promotion(tmp_path):
    lock = compare.decision("3" * 64, "a" * 64, False, 1024)
    f = tmp_path / "choice.json"
    raw = canonical(lock)
    f.write_bytes(raw)
    compare.validate_choice(compare.read_lock(f, digest(raw)), "3" * 64)
    f.write_bytes(raw + b" ")
    with pytest.raises(ValueError, match="changed camera"):
        compare.read_lock(f, digest(f.read_bytes()))
    for patch in (
        {"complete": False},
        {"starts": 120},
        {"proposal": "local"},
        {"parent": "9" * 64},
        {"code": {}},
        {"report": "a"},
    ):
        with pytest.raises(ValueError, match="invalid camera"):
            compare.validate_choice(dict(lock, **patch), "3" * 64)
    for panel in study.PANELS:
        with pytest.raises(ValueError, match="reserved panel"):
            compare.perform(*(tmp_path,) * 4, "0" * 64, panel, pilot=True)
    assert joint_train.SELECTION == lock["parent"]
