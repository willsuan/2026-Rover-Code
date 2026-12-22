import math
import numpy as np
import pytest

from rover_replay.bench.energy import PowerTrace, time_quantile
from rover_replay.bench import resource, stop_trace
from rover_replay.records import canonical, parse
from rover_replay.cli import main


def test_sliding_peak_is_not_at_sample_boundary():
    p = PowerTrace([8, 9, 10], [0.0, 10.0, 0.0])
    r = p.peak(1.0)
    assert r["start_s"] == pytest.approx(0.5) and r["mean_w"] == pytest.approx(7.5)
    assert p.watt_hours == pytest.approx(10 / 3600)
    assert p.peak(2.0)["mean_w"] == pytest.approx(5.0)
    with pytest.raises(ValueError):
        p.peak(2.01)


def test_irregular_trace_against_dense_search():
    rng = np.random.default_rng(22)
    for _ in range(18):
        time = np.cumsum(rng.uniform(0.04, 0.3, 24))
        power = rng.uniform(0.1, 120, len(time))
        p = PowerTrace(time, power)
        window = float(rng.uniform(0.09, 1.1))
        peak = p.peak(window)
        t = np.linspace(0.0, p.t[-1] - window, 4500)
        mean = (p.integral(t + window) - p.integral(t)) / window
        assert mean.max() - 1.0e-8 <= peak["mean_w"] <= mean.max() + 0.01


def test_weighted_quantiles_and_input_checks():
    assert time_quantile([0, 1, 2, 100], [99, 99, 1, 99], 0.95) == 1
    for t, w in [([0, 0], [1, 1]), ([0, 1], [-1, 2]), ([1, 2], [math.nan, 1])]:
        with pytest.raises(ValueError):
            PowerTrace(t, w)


@pytest.mark.parametrize(
    "fault,flag",
    [
        ("overload", "window_margin"),
        ("gap", "sampling_gap"),
        ("loss", "unaccounted_frames"),
        ("unknown", "missing_capacity"),
    ],
)
def test_screen_faults(fault, flag):
    r = resource.analyze(*resource.fixture(fault, 65000))
    assert (
        flag in r["flags"] and "shorter_than_hour" in r["flags"] and not r["approval"]
    )


def test_full_synthetic_hour():
    data, cfg = resource.fixture()
    r = resource.analyze(data, cfg)
    assert not r["approval"] and not r["flags"] and r["scope"] == "generated"
    assert 71 <= r["integrated_wh"] <= 73.0
    assert r["captured"] == 72000
    cfg = parse(cfg)
    cfg["energy_wh"] = 50
    cfg["windows"] = [dict(duration_ms=30, limit_w=200.0)]
    r = resource.analyze(data, canonical(cfg))
    assert sorted(r["flags"]) == ["energy_margin", "unresolved_window"]


@pytest.mark.parametrize(
    "fault,flag",
    [
        ("held_rail", "never_off_powered_aux"),
        ("restart", "restart_after_release"),
        ("rolling", "motion_after_rest"),
        ("arm", "no_sustained_rest"),
        ("gap", "sampling_gap"),
        ("limits", "unreviewed_limits"),
        ("support", "support_uncertain"),
        ("early_end", "release_unobserved"),
    ],
)
def test_stop_faults(fault, flag):
    r = stop_trace.inspect(*stop_trace.fixture(fault))
    assert flag in r["flags"] and not r["approval"]


def test_upper_bounds_and_distinct_witnesses():
    raw, config = stop_trace.fixture()
    r = stop_trace.inspect(raw, config)
    assert not r["flags"] and not r["approval"]
    assert r["upper_off_ms"] == dict(
        eligible=32, drive_active=52, arm_active=62, powered_main=72, powered_aux=92
    )
    assert r["observed_rest_upper_ms"] == 252
    cfg = parse(config)
    cfg["motion_meter"] = cfg["input_meter"]
    with pytest.raises(ValueError):
        stop_trace.inspect(raw, canonical(cfg))


def test_cli_flags_and_repeat(tmp_path):
    assert (
        main(["bench", "halt", "--fixture", str(tmp_path), "--fault", "rolling"]) == 2
    )
    assert (
        main(
            [
                "bench",
                "halt",
                "--csv",
                str(tmp_path / "measurement.csv"),
                "--config",
                str(tmp_path / "profile.json"),
            ]
        )
        == 2
    )
