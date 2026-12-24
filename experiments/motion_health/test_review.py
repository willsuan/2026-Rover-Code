from types import SimpleNamespace

import numpy as np
import pytest

from rover_dynamics.recording import import_capture
from rover_replay.identification import fixture
from .review import Review


class Diagnostic:
    identity = "diagnostic"

    def scores(self, h):
        return dict(temporal=h.gyro.mean(1))


class Motion:
    identity = "motion"

    def predict(self, q):
        return SimpleNamespace(
            path=np.zeros((len(q.plan), 20, 3)), measured=np.zeros((len(q.plan), 20, 3))
        )


def test_no_fabricated_pose_or_future_readings_in_checks():
    x = import_capture(fixture(rows=530), source="field")
    review = Review(Motion(), Diagnostic(), {"temporal": 0.0}, "example")
    a = review.inspect(x, declared_initial_rest=True)
    assert a["unused_ticks"] == 130
    assert [w["start_rest_declared"] for w in a["windows"]] == [True, False]
    assert a["pose"] is None
    for w in a["windows"]:
        assert w["reference"] is None
        assert "thresholds_only_tested_in_simulation" in w["limitations"]
    x.heldout_yaw_rate[:] = 3.14
    b = review.inspect(x, declared_initial_rest=True)
    assert a["windows"][0]["checks"] == b["windows"][0]["checks"]
    assert b["windows"][0]["mean_abs_yaw_rate_radps"] == pytest.approx(3.14)


def test_paired_examples_share_future_and_pose():
    pytest.importorskip("mujoco")
    from .example import examples

    raw = examples()
    a, b = [
        import_capture(raw[name + ".csv"], source="synthetic", pose=raw["pose.csv"])
        for name in ("nominal", "offset")
    ]
    np.testing.assert_allclose(b.query.history.gyro - a.query.history.gyro, 0.08)
    np.testing.assert_array_equal(a.heldout_yaw_rate, b.heldout_yaw_rate)
    np.testing.assert_array_equal(a.path, b.path)
    np.testing.assert_array_equal(a.query.history.encoder, b.query.history.encoder)
    review = Review(Motion(), Diagnostic(), {"temporal": 0.04}, "example")
    item = review.inspect(a)["windows"][0]
    assert "history_start_rest_unconfirmed" in item["limitations"]
    assert item["reference"]["position_m"] == pytest.approx(
        np.linalg.norm(a.path[0, -1, :2])
    )
