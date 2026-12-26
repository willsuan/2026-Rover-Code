"""Check the offline payload, separate camera clocks and measurement precision."""

from __future__ import annotations

import numpy as np
import pytest
from rover_replay.records import parse

from . import review


def test_track_overlay_preserves_launch_and_camera_timestamps():
    times = np.arange(83)
    estimate = np.stack([times * 0.001, np.zeros_like(times), times * 0.0003], 1)
    x = dict(
        poses=np.repeat(estimate, 5, axis=0)[:411],
        estimate=estimate,
        received=times % 2 == 0,
        supported=times[1:] % 2 == 0,
    )
    outcomes = dict(
        declined=False,
        success=False,
        strike=True,
        reason="contact",
        hold_ms=100,
        first_ms=82,
        observed_ms=100,
        peak_n=1.001,
        geometry="test",
        end_m=0.2,
        end_yaw_rad=0.07,
        end_speed_mps=0.01,
        end_turn_radps=0.01,
        unsettled=False,
        calls=1,
        delivered=42,
        supported=41,
    )
    t = review.track("precision", x, outcomes)
    assert t["actual"] == t["estimate"] and len(t["actual"]) == 83
    assert t["received"] == "10" * 41 + "1"
    assert t["support"] == "00" + "10" * 40 + "1"
    assert t["outcome"]["first_ms"] == 82
    with pytest.raises(ValueError):
        review.track("precision", x, dict(outcomes, declined=True))


def test_template_is_self_contained_and_data_is_not_markup():
    data = dict(source="</script>", scope="synthetic", pilot=True, cases=[])
    html = review.page(data)
    assert b"__MEASUREMENTS__" not in html
    assert b"<script src" not in html and b"http:" not in html and b"https:" not in html
    _, section = html.split(b'<script type="application/json" id="data">')
    raw = section.split(b"</script>")[0]
    assert b"<" not in raw and parse(raw) == data
