from copy import deepcopy
from dataclasses import replace
from types import SimpleNamespace
import numpy as np
import pytest
from rover_replay.records import canonical, digest

from . import cases, replay, score, study
from .. import corpus, portable


def batch():
    m = corpus.SHARD
    return dict(
        video=np.arange(m, dtype=np.uint8)[:, None, None, None, None]
        + np.ones((m, 4, 6, 8, 3), dtype=np.uint8),
        disparity=np.arange(m, dtype=np.uint16)[:, None, None]
        + np.ones((m, 8, 8), dtype=np.uint16),
        gyro=np.arange(m * 20, dtype="<f4").reshape(m, 20) * 0.0001,
        past=np.zeros((m, 20, 2)),
        plans=np.zeros((m, 7, 20, 2)),
    )


@pytest.mark.parametrize("name", cases.CAMERA + cases.YAW)
def test_sensor_interventions_are_local_and_reproducible(name):
    raw = batch()
    original = deepcopy(raw)
    changed = cases.intervene(raw, name, 0)
    again = cases.intervene(raw, name, 0)
    for key, x in raw.items():
        np.testing.assert_array_equal(original[key], x)
        np.testing.assert_array_equal(changed[key], again[key])
        if (
            key in ("past", "plans")
            or name in cases.CAMERA
            and key == "gyro"
            or name in cases.YAW
            and key != "gyro"
        ):
            np.testing.assert_array_equal(changed[key], x)
    if name == "wrong_view":
        for k in ("video", "disparity"):
            np.testing.assert_array_equal(changed[k], np.roll(raw[k], 1, axis=0))
    if name in ("masked", "blank"):
        assert not changed["video"][:, :, :, 2:6].any()
        assert not changed["disparity"][:, :, 2:6].any()
    if name.startswith("noise"):
        assert not np.array_equal(
            changed["gyro"], cases.intervene(raw, name, corpus.SHARD)["gyro"]
        )
    with pytest.raises(ValueError):
        cases.intervene(raw | dict(encoder=np.zeros((32, 20, 6))), name, 0)


def test_inspection_denies_mismatched_sensors():
    system = replay.System(None, None, None)
    incomplete = {k: None for k in replay.IMAGES}
    for k in replay.VISION:
        with pytest.raises(ValueError):
            system.inspect(k, incomplete | {"gyro": None}, portable.STAMP)
    for k in replay.GYRO:
        with pytest.raises(ValueError):
            system.inspect(k, incomplete | dict(encoder=0, gyro=0), portable.STAMP)
        with pytest.raises(ValueError):
            system.inspect(k, incomplete, portable.STAMP)
    with pytest.raises(ValueError):
        system.inspect("neural", incomplete, dict(images=[0, 0, 0, 0]))
    with pytest.raises(ValueError):
        cases.collect(None, None, "test", pilot=True)
    with pytest.raises(ValueError):
        cases.partition("untouched")


def simulated(n, panel):
    rng = np.random.default_rng(88)
    actual = rng.normal(size=(n, 7, 4, 5)) * 0.01
    actual[..., 0] += 1.2
    hit = rng.uniform(size=(n, 7)) < 0.04
    support = np.ones((n, 7), bool)
    scores = rng.uniform(0.01, 0.2, size=(n, 7)) + 0.6 * hit
    strip = rng.uniform(0.0, 0.4, size=(n, 7)) + 0.4 * hit
    measured = np.zeros((n, 20, 7))
    rows = {}
    for k in replay.METHODS:
        d = dict(
            states=actual,
            scores=scores,
            support=support,
            raw_support=support,
            strip=strip,
            status=np.zeros(n, int),
        )
        if k != "measured":
            d.update(rigid=strip, rigid_support=support)
        if k not in cases.REFERENCES:
            d.update(
                rates=measured,
                status=np.ones(n, int),
                estimated_noise=np.zeros(n),
                estimated_offset=np.zeros(n),
            )
        rows[k] = d
    return cases.Collection(
        rows, actual, hit, measured, np.arange(n) % 2 == 0, "synthetic", panel
    ).check()


def test_calibration_is_paired_and_replayed_as_locked(tmp_path):
    x = simulated(corpus.COUNTS["calibration"], "calibration")
    levels = score.calibrate(x)
    assert score.validate(levels) == levels
    path = tmp_path / "thresholds.json"
    doc = canonical(
        dict(
            version="rate-calibration-1",
            locked="parent",
            groups=len(x),
            thresholds=levels,
        )
    )
    path.write_bytes(doc)
    assert study.cutoffs(path, digest(doc), "parent") == levels
    with pytest.raises(ValueError):
        study.cutoffs(path, digest(doc), "different")
    with pytest.raises(ValueError):
        study.cutoffs(path, "incorrect", "parent")
    with pytest.raises(ValueError):
        score.calibrate(replace(x, panel="dev"))
    with pytest.raises(ValueError):
        score.calibrate(simulated(64, "calibration"))
    y = simulated(64, "wrong_view")
    stats, choices, rows = score.measure(y, levels)
    assert stats["resampling"] == "shard"
    assert choices["mixture.selected"].shape == (len(y), 5)
    assert stats["paired"]["mixture-fixed"]["endpoint_m"]["hi"] == 0
    np.testing.assert_array_equal(rows["neural.useful"], rows["fixed.useful"])
    with pytest.raises(ValueError):
        score.measure(y)
    with pytest.raises(ValueError):
        score.measure(replace(y, panel="dev"), levels)
    levels["fixed"]["radius"]["n"] = 3
    with pytest.raises(ValueError):
        score.validate(levels)


def test_guard_consistency_and_status_checked_for_every_start():
    for key in ("rigid", "rigid_support", "status"):
        x = simulated(32, "dev")
        z = x.tape["neural"]
        z[key] = z[key].copy()
        if key == "status":
            z[key][0] = 2
        else:
            z[key][0, 0] = 0
        with pytest.raises(ValueError):
            x.check()


def test_field_partition_precedes_sensing():
    seen = {}

    class Stop(Exception):
        pass

    def inspect(name, fields, stamps):
        seen[name] = set(fields)
        raise Stop

    stub = SimpleNamespace(inspect=inspect)
    source = {k: None for k in portable.FIELDS}
    for name in replay.METHODS:
        with pytest.raises(Stop):
            cases.one(stub, source, name)
        assert ("encoder" in seen[name]) == (name == "measured")
        assert ("gyro" in seen[name]) == (name not in replay.VISION)
        assert replay.IMAGES <= seen[name]


def test_held_collection_checks_lock_before_replay():
    with pytest.raises(ValueError):
        study.run(None, None, None, None, None, None, "test")
    with pytest.raises(ValueError):
        study.run(None, None, None, None, None, None, "calibration", thresholds="wrong")
    with pytest.raises(ValueError):
        study.run(None, None, None, None, None, None, "dev", video="wrong")
