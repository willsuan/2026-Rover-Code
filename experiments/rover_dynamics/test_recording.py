import numpy as np
import pytest

from rover_replay.identification import COLUMNS, fixture
from .recording import import_capture, reference_csv


def test_nonoverlap_provenance_and_no_fake_location():
    raw = fixture(seed=930, rows=500)
    result = import_capture(raw, source="synthetic")
    assert result.query.plan.shape == (2, 20, 2)
    assert result.path is None and result.pose_sha256 is None
    assert result.start_ms.tolist() == [2000, 6000]
    assert result.unused_ticks == 100
    assert result.heldout_rates.shape == (2, 20, 6)
    assert result.heldout_yaw_rate.shape == (2, 20)
    with pytest.raises(ValueError, match="provenance"):
        import_capture(raw, source="unknown")
    with pytest.raises(ValueError, match="four seconds"):
        import_capture(fixture(rows=189), source="bench")


def test_independent_label_and_frame():
    raw = fixture(rows=400)
    p = np.zeros((401, 3))
    p[:, 2] = np.pi / 2
    p[:, 1] = np.arange(401) / 100
    reference = reference_csv(p)
    result = import_capture(raw, source="synthetic", pose=reference)
    np.testing.assert_allclose(result.path[:, -1], [[1, 0, 0], [1, 0, 0]], atol=1e-12)
    for delta in (1, 20):
        with pytest.raises(ValueError, match="alignment"):
            import_capture(raw, source="bench", pose=reference_csv(p, delta))
    p[390, 1] -= 1
    with pytest.raises(ValueError, match="discontinuity"):
        import_capture(raw, source="bench", pose=reference_csv(p))


def test_refuse_cadence_mismatch_and_future_observation_leak():
    raw = fixture(rows=200)
    original = import_capture(raw, source="synthetic")
    lines = raw.decode().splitlines()
    assert len(lines[189].split(",")) == len(COLUMNS)

    def edited(i, j, n):
        changed = list(lines)
        fields = changed[i].split(",")
        fields[j] = str(n)
        changed[i] = ",".join(fields)
        return "\n".join(changed).encode()

    with pytest.raises(ValueError, match="100 ms"):
        import_capture(edited(142, 1, 0.046), source="synthetic")
    with pytest.raises(ValueError, match="timestamps"):
        import_capture(edited(99, 0, 70000), source="synthetic")
    changed = import_capture(edited(170, 3, 9.1), source="synthetic")
    assert not np.array_equal(changed.heldout_rates, original.heldout_rates)
    np.testing.assert_array_equal(
        changed.query.history.encoder, original.query.history.encoder
    )


def test_simulated_recording_roundtrip():
    pytest.importorskip("mujoco")
    from .episodes import draw, simulate
    from .observations import inputs, targets
    from dataclasses import fields

    trace = simulate(draw(439, "dev", 5))
    a = {f.name: getattr(trace, f.name)[None] for f in fields(trace)}
    expected = inputs(a, tail=False)
    labels = targets(a)
    record = import_capture(
        trace.as_csv(), source="synthetic", pose=reference_csv(trace.pose)
    )
    np.testing.assert_allclose(record.path, labels.path[:, :20], atol=1e-9)
    np.testing.assert_array_equal(record.heldout_rates, labels.encoder[:, :20])
    np.testing.assert_array_equal(record.query.history.gyro, expected.history.gyro)
    np.testing.assert_array_equal(record.query.plan, expected.plan)


def test_only_measured_sensor_channels_required():
    from .recording import SENSOR_HEADER

    raw = fixture(rows=450)
    lines = raw.decode().splitlines()

    def signals():
        return (
            "\n".join(
                [",".join(SENSOR_HEADER)]
                + [
                    ",".join([*row.split(",")[:9], row.split(",")[10]])
                    for row in lines[1:]
                ]
            )
            + "\n"
        ).encode()

    a = import_capture(raw, source="bench")
    b = import_capture(signals(), source="bench")
    assert b.path is None
    np.testing.assert_array_equal(a.query.history.encoder, b.query.history.encoder)
    np.testing.assert_array_equal(a.query.history.gyro, b.query.history.gyro)
    np.testing.assert_array_equal(a.heldout_yaw_rate, b.heldout_yaw_rate)
    np.testing.assert_array_equal(a.heldout_rates, b.heldout_rates)
    with pytest.raises(ValueError):
        import_capture(signals().replace(b"gyro_radps", b"yaw_dps"), source="bench")
    for index in (1, 167, 420):
        for column, value in ((0, "12.5"), (4, "21"), (7, "nan"), (10, "-8.01")):
            saved = lines[index]
            row = saved.split(",")
            row[column] = value
            lines[index] = ",".join(row)
            with pytest.raises(ValueError):
                import_capture(signals(), source="field")
            lines[index] = saved
