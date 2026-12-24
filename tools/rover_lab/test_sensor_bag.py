"""Actual ROS 2 CDR in temporary bags. No ROS middleware, network or device."""

from __future__ import annotations

from copy import deepcopy
import io

import numpy as np
import pytest

from rover_replay.records import canonical, parse, digest
import visual_review
import forecast_review
import read_sensor_bag as cli
import make_sensor_bag as fixture
from sensor_bag import align, scan, publish
from sensor_bag.profile import Profile, MS


@pytest.fixture(scope="module")
def data():
    pytest.importorskip("mujoco")
    from make_visual_fixture import specimen

    return specimen(357, "clean", "none", blocks=4)


@pytest.fixture
def sample(data):
    return fixture.events(data)


def write(tmp_path, data, sample, omit=()):
    profile, rows = sample
    bag = tmp_path / "bag"
    rig = tmp_path / "rig.json"
    rates = tmp_path / "drive.json"
    fixture.record(bag, rows, omit=omit)
    rig.write_bytes(canonical(profile))
    rates.write_bytes(data["rates.json"])
    return bag, rig, tmp_path / "out", rates


def selected(rows, key):
    return [x for k, t, x in rows if k == key]


def shift(msg, ns):
    x = msg.header.stamp
    x.sec, x.nanosec = divmod(x.sec * scan.SEC + x.nanosec + ns, scan.SEC)


def test_bag_round_trip(tmp_path, data, sample, capsys):
    bag, rig, out, rates = write(tmp_path, data, sample)
    assert cli.main(["topics", str(bag)]) == 0
    cs = parse(capsys.readouterr().out)["connections"]
    assert len(cs) == 5 and all(c["encoding"] == "cdr" for c in cs)
    audit = tmp_path / "audit.json"
    for name, target in (("audit", audit), ("extract", out)):
        args = [name, str(bag), str(rig), str(target), "--rates", str(rates)]
        assert cli.main(args) == 0
        assert cli.main(args + ["--verify"]) == 0
        assert cli.main(args) == 2
    details = parse(audit.read_bytes())
    assert details["errors"] == []
    assert details["channels"]["imu"]["count"] == 121
    assert details["imu"]["counts"] == {"selected": 121}
    assert details["imu"]["delta_ns"]["min"] == 75_000
    assert details["motion"]["optical_intervals"] == 4
    assert details["pairing"]["skew_ns"]["max"] == 200_000
    rec = visual_review.open_recording(out)
    anchor = parse(data["body.json"])
    assert rec.spec["camera"] == parse(data["frames/run.json"])["camera"]
    assert rec.spec["observations"][0]["ready_ns"] == 2108 * MS
    assert rec.rates == data["rates.json"]
    assert not (out / "reference.json").exists()
    np.testing.assert_allclose(
        rec.up, np.array(anchor["up_at_rest"]) / np.linalg.norm(anchor["up_at_rest"])
    )
    for a, b in zip(rec.body["gyro"], anchor["gyro"], strict=True):
        np.testing.assert_allclose(a["rad_s"], b["rad_s"], atol=1e-15)
        assert a["taken"]["error_ms"] == 1
    for i, b in enumerate(rec.frames()):
        with np.load(io.BytesIO(data[f"frames/exposure-{i:04d}.npz"])) as a:
            np.testing.assert_array_equal(b.left, a["left"])
            np.testing.assert_array_equal(b.right, a["right"])
    reviewed = visual_review.review(out)
    assert reviewed["camera_profile"] and reviewed["origin"] == "synthetic"
    assert reviewed["intervals"] == 4 and not reviewed["missing"]


def test_stereo_without_drive(tmp_path, data, sample):
    cfg, rows = sample
    del cfg["imu"], cfg["topics"]["imu"]
    bag, rig, out, _ = write(tmp_path, data, sample, omit=["imu"])
    answer = publish.extract(bag, rig, out)
    assert "motion" not in answer and answer["body_sha256"] is None
    assert len(answer["images"]) == 5
    assert not (out / "rates.json").exists()
    assert parse((out / "frames/run.json").read_bytes())["origin"] == "synthetic"
    with pytest.raises(ValueError, match="IMU profile"):
        align.select(scan.collect(bag, Profile(cfg)), data["rates.json"])


def test_stereo_pair_loss_keeps_opportunities(tmp_path, data, sample):
    cfg, rows = sample
    # Third right frame has no CameraInfo at the corresponding capture stamp.
    shift(selected(rows, "right_info")[2], 1)
    bag, rig, out, rates = write(tmp_path, data, sample)
    doc = publish.extract(bag, rig, out, rates)
    assert doc["pairing"]["left_rejections"] == {"no_stamped_calibration": 1}
    assert doc["motion"]["counts"] == {"selected": 4, "no_pair_in_time": 1}
    assert doc["motion"]["optical_intervals"] == 2
    body = parse((out / "body.json").read_bytes())
    assert len(body["pairs"]) == 5 and body["pairs"][2] is None
    assert body["pairs"][3]["sample"] == "pair-0003"
    assert visual_review.review(out)["missing"] == 2


def test_gap_report_survives_refused_extract(tmp_path, data, sample):
    cfg, rows = sample
    first = selected(rows, "imu")[33]
    rows[:] = [x for x in rows if x[2] is not first]
    bag, rig, out, rates = write(tmp_path, data, sample)
    audit = tmp_path / "audit.json"
    assert (
        cli.main(["audit", str(bag), str(rig), str(audit), "--rates", str(rates)]) == 2
    )
    result = parse(audit.read_bytes())
    assert result["errors"] and result["imu"]["association"][33]["status"] == "missing"
    with pytest.raises(ValueError, match="gyro opportunity"):
        publish.extract(bag, rig, out, rates)
    assert not out.exists()
    assert publish.extract(bag, rig, out)["pairing"]["accepted"] == 5


def test_seal_and_changed_stream(tmp_path, data, sample, monkeypatch):
    bag, rig, out, rates = write(tmp_path, data, sample)
    with pytest.raises(ValueError, match="separate output"):
        publish.extract(bag, rig, bag / "extract", rates)
    doc = publish.extract(bag, rig, out, rates)
    (out / "downstream.json").write_text("review")
    publish.extract(bag, rig, out, rates, verify=True)
    f = out / "frames" / "pair-0001.npz"
    assert doc["images"]["pair-0001"] == digest(f.read_bytes())
    f.write_bytes(f.read_bytes()[:-1] + b"1")
    with pytest.raises(ValueError, match="changed file"):
        publish.extract(bag, rig, out, rates, verify=True)
    source = scan.messages
    passes = []

    def altered(*args):
        passes.append(1)
        for key, t, b, m in source(*args):
            yield key, t + (len(passes) - 1), b, m

    monkeypatch.setattr(scan, "messages", altered)
    dest = tmp_path / "changed"
    with pytest.raises(ValueError, match="changed during"):
        publish.extract(bag, rig, dest, rates)
    assert not dest.exists()


def test_extra_calibration_and_stream_identity(tmp_path, data, sample):
    cfg, rows = sample
    cfg["origin"] = "recorded"
    bag, rig, out, rates = write(tmp_path, data, sample)
    with pytest.raises(ValueError, match="unmatched run"):
        publish.extract(bag, rig, out, rates)
    cfg["origin"] = "synthetic"
    cfg["epoch"] += 1
    rig.write_bytes(canonical(cfg))
    with pytest.raises(ValueError, match="unmatched run"):
        publish.extract(bag, rig, out, rates)
    cfg["epoch"] -= 1
    cfg["topics"]["imu"] = "/virtual/unrelated"
    rig.write_bytes(canonical(cfg))
    with pytest.raises(ValueError, match="connection"):
        publish.extract(bag, rig, out, rates)
    assert not out.exists()


@pytest.mark.parametrize(
    "field,bad",
    [
        ("origin", "unknown"),
        ("epoch", True),
        ("rectified", 1),
        ("right_frame", "left-optical"),
        ("topics.left", "left"),
        ("topics.right", "/virtual/left"),
        ("recorder_offset_ns", 0.0),
        ("camera_clock.bound_ns", 2 * MS + 1),
        ("imu.clock.bound_ns", -1),
        ("imu.specific_force", False),
        ("imu.rest_evidence", ""),
        ("imu.health_evidence", "unknown?"),
        ("imu.body_from_imu", [[1, 0, 0], [0, -1, 0], [0, 0, 1]]),
        ("imu.units", "cm-deg"),
        ("imu.body_from_optical", np.eye(3).tolist()),
        ("extra", None),
    ],
)
def test_config_refusals(sample, field, bad):
    cfg, _ = sample
    sub = cfg
    parts = field.split(".")
    for k in parts[:-1]:
        sub = sub[k]
    sub[parts[-1]] = bad
    with pytest.raises(ValueError):
        Profile(cfg)


def acquire(cfg, rows):
    # Exercise the same field checks as the serialized path with adversarial numeric values.
    run = scan.Run(Profile(cfg))
    for key, t, m in sorted(rows, key=lambda x: x[1]):
        run.add(key, t, b"test-only", m)
    return run.finish()


@pytest.mark.parametrize(
    "fault,match",
    [
        ("calibration", "calibration changed"),
        ("nonfinite", "intrinsic"),
        ("sign", "projection pair"),
        ("rot", "intrinsic"),
        ("vertical", "horizontal"),
        ("padded", "stride"),
        ("encoding", "mono8"),
        ("size", "camera and image"),
        ("frame", "unexpected frame"),
        ("bin", "binned"),
        ("time", "reversed"),
        ("negative", "integer"),
        ("future", "acquisition before"),
        ("invalid", "unavailable"),
        ("bad-gyro", "nonfinite"),
    ],
)
def test_invalid_sensor_fails_before_exposure(data, sample, fault, match):
    p, rows = sample
    left = selected(rows, "left")
    right = selected(rows, "right_info")
    omega = selected(rows, "imu")
    if fault == "calibration":
        right[-1].k[0] += 1.0e-6
    if fault == "nonfinite":
        right[-1].d[0] = np.nan
    if fault == "sign":
        for m in right:
            m.p[3] *= -1
    if fault == "rot":
        right[0].r[0] *= -1
    if fault == "vertical":
        right[0].p[7] = 0.05
    if fault == "padded":
        left[-1].step -= 4
    if fault == "encoding":
        left[0].encoding = "16UC1"
    if fault == "size":
        for m in left:
            m.width -= 1
    if fault == "frame":
        left[0].header.frame_id = p["right_frame"]
    if fault == "bin":
        right[0].binning_x = 2
    if fault == "time":
        shift(omega[1], -20 * MS)
    if fault == "negative":
        left[1].header.stamp.sec = -1
    if fault == "future":
        shift(left[0], 7 * MS)
    if fault == "invalid":
        omega[1].angular_velocity_covariance[0] = -1
    if fault == "bad-gyro":
        omega[40].angular_velocity.x = np.nan
    with pytest.raises(ValueError, match=match):
        acquire(p, rows)


def test_ambiguous_exposures_do_not_compete(data, sample):
    p, rows = sample
    key, receipt, m = next(x for x in rows if x[0] == "right")
    extra = deepcopy(m)
    shift(extra, 100_000)
    rows.append((key, receipt + 1, extra))
    decision = align.select(acquire(p, rows), data["rates.json"])
    assert decision.slots == [None, 0, 1, 2, 3]
    assert decision.audit["pairing"]["left_rejections"] == {"ambiguous": 1}
    assert decision.audit["pairing"]["unused"]["right"] == 2


@pytest.mark.parametrize(
    "fault,reason",
    [
        ("two", "ambiguous"),
        ("too_far", "missing"),
        ("rounded_late", "late"),
        ("rounded_early", "early"),
        ("budget", "clock_budget"),
    ],
)
def test_gyro_interval_boundaries(data, sample, fault, reason):
    p, rows = sample
    i = next(i for i, row in enumerate(rows) if row[0] == "imu")
    key, t, m = rows[i]
    if fault == "two":
        twin = deepcopy(m)
        shift(twin, 100_000)
        rows.append((key, t + 10_000, twin))
    if fault == "too_far":
        shift(m, 825_001)  # 900001 ns displacement plus a 100000 ns bound.
    if fault == "rounded_late":
        rows[i] = (key, t + 16 * MS + 1, m)
    if fault == "rounded_early":
        rows[i] = (key, t - 1 * MS - 1, m)
    if fault == "budget":
        p["imu"]["clock"]["bound_ns"] = MS + 1
    decision = align.select(acquire(p, rows), data["rates.json"])
    assert decision.audit["imu"]["association"][0]["status"] == reason
    assert decision.errors and decision.body is None


@pytest.mark.parametrize("delta,accepted", [(500_000, True), (500_001, False)])
def test_clock_sum_includes_rounded_rate_error(data, sample, delta, accepted):
    p, rows = sample
    for k in ("right", "right_info"):
        shift(selected(rows, k)[0], delta)
    result = align.select(acquire(p, rows), data["rates.json"])
    assert result.audit["pairing"]["accepted"] == 5
    assert (result.slots[0] is not None) == accepted


def test_unrelated_acceleration_and_wrong_mount_fail(data, sample):
    p, rows = sample
    for m in selected(rows, "imu"):
        m.linear_acceleration.z = 0.0
    plan = align.select(acquire(p, rows), data["rates.json"])
    assert plan.errors == ["inconsistent stationary specific force"]


def test_nonmatching_mount_never_calls_synthetic_forecast(tmp_path, data, sample):
    cfg, rows = sample
    cfg["imu"]["body_from_optical"][2][-1] += 0.02
    bag, rig, out, rates = write(tmp_path, data, sample)
    publish.extract(bag, rig, out, rates)
    actual = visual_review.review(out)
    assert actual["camera_profile"] is None and actual["method"] == "guard"
    with pytest.raises(ValueError, match="matched no-encoder"):
        forecast_review.issued(rates.read_bytes(), actual)
