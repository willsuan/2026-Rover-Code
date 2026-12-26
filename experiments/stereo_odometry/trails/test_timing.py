"""A second clip order must keep every numerical decision."""

from dataclasses import replace
import numpy as np
import pytest
from rover_replay.records import canonical, digest

from ..window.test_fast import view
from . import timing as t, verdict as v


def test_setup_counts_toward_first_interval_and_ties_miss_the_deadline(tmp_path):
    old = dict(setup=1_000_000, frames=[1_000_000] + [98_000_000] * 16)
    new = dict(setup=1_000_000, frames=[1_000_000] + [75_000_000] * 16)
    rows = [dict(reference=old, reduced=new) for _ in range(4)]
    report = t.summary(rows, count=1)
    assert all(report["criteria"].values())
    assert report["paths"]["reference"]["over_100ms"] == 4
    assert report["paths"]["reference"]["interval_ms"]["max"] == 100.0
    assert report["paths"]["reduced"]["interval_ms"]["max"] == 77.0
    assert report == t.summary(rows, count=1)
    with pytest.raises(ValueError):
        t.summary(rows, count=2)
    path = tmp_path / "test.json"
    entry = dict(
        format="stereo-trails-elapsed-1",
        order="reference",
        pilot=False,
        source="test",
        opencv=dict(reported=1),
        ns=rows,
        sections={"22": report},
        overall=report,
    )
    path.write_bytes(canonical(entry))
    assert v.checked_times(path, "test", "reference", [22])["digest"] == digest(
        path.read_bytes()
    )
    with pytest.raises(ValueError):
        v.checked_times(path, "test", "reduced", [22])
    entry["overall"]["paths"]["reference"]["over_100ms"] = 3
    path.write_bytes(canonical(entry))
    with pytest.raises(ValueError):
        v.checked_times(path, "test", "reference", [22])


def test_readout_has_no_order_or_future_dependency():
    pytest.importorskip("_stereo_window")
    pytest.importorskip("_stereo_patch")
    t.opencv.serial()
    raw = view(349)

    def image(i):
        return replace(
            raw, left=np.roll(raw.left, i, axis=0), right=np.roll(raw.right, i, axis=0)
        )

    episodes = [(100 + i, 100000 * i + 5, image(i)) for i in range(17)]
    a, s = t.paired(episodes, "reference")
    b, q = t.paired(episodes, "reduced")
    assert a == b
    assert len(s["reduced"]["frames"]) == len(q["reference"]["frames"]) == 17
    assert a["reduced"]["recoveries"] > 0
    with pytest.raises(ValueError):
        t.paired(episodes[:14], "reference")
