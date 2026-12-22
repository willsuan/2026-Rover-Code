import pytest

from rover_replay.manip.seat import correction
from rover_replay.mobile import trial


def window(end, height, action):
    return [
        dict(
            ms=t,
            action=action,
            observation=dict(
                stamp=dict(epoch=1, ms=t),
                bottom_m=height,
                drift_m=0.004,
                speed_m_s=0.001,
                open=False,
                left=True,
                right=True,
                referenced=True,
                video=True,
            ),
        )
        for t in range(end - 100, end + 1, 20)
    ]


def test_use_only_stable_retained_samples():
    raw = window(500, 0.102, "retain") + window(12000, 0.095, "travel")
    assert correction(raw, 500, 12000) == pytest.approx(0.004)
    assert correction(raw, 500, 12000, profile="seat-1") == pytest.approx(0.006)
    with pytest.raises(ValueError, match="seat_profile"):
        correction(raw, 500, 12000, profile="other")
    assert (
        correction(
            window(500, 0.102, "retain") + window(12000, 0.102, "travel"), 500, 12000
        )
        == 0
    )
    assert (
        correction(
            window(500, 0.102, "retain") + window(12000, 0.0931, "travel"), 500, 12000
        )
        == 0.0055
    )
    for bad in (
        raw[:-1],
        raw[1:3] + raw[4:],
        raw[::-1],
        raw[:6] + window(12000, 0.087, "travel"),
    ):
        with pytest.raises(ValueError):
            correction(bad, 500, 12000)


@pytest.mark.parametrize(
    "key,value",
    [
        ("bottom_m", 0.102),
        ("left", False),
        ("video", False),
        ("speed_m_s", 0.1),
        ("drift_m", 0.012),
    ],
)
def test_reject_inconsistent_measurement(key, value):
    raw = window(500, 0.102, "retain") + window(12000, 0.095, "travel")
    raw[-1]["observation"][key] = value
    with pytest.raises(ValueError):
        correction(raw, 500, 12000)


def test_no_change_to_tracking_limit_or_drive():
    pytest.importorskip("mujoco")
    a, b = trial(85520, adapt=False), trial(85520)
    assert a["reason"] == "tracking" and a["tracking_rad"] > 0.012
    assert not a["verified"]
    assert b["verified"] and 0.004 < b["seat_m"] <= 0.0055
    assert 0 < b["peak_deck_n"] < a["peak_deck_n"]
    assert b["tracking_rad"] < 0.012 and b["settled"]
    assert a["route"] == b["route"] and a["samples_sha256"] == b["samples_sha256"]


def test_slow_finish_reduces_impact_without_changing_destination():
    pytest.importorskip("mujoco")
    a, b = trial(85555, gentle=False), trial(85555)
    assert a["verified"] and b["verified"]
    assert b["peak_deck_n"] < 0.6 * a["peak_deck_n"]
    assert a["seat_m"] == b["seat_m"] and b["elapsed_ms"] > a["elapsed_ms"]
    assert a["samples_sha256"] == b["samples_sha256"]
    assert a["route"] == b["route"]
