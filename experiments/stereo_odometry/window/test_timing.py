"""Every reported duration maps to an independently checked stereo increment."""

from dataclasses import replace
import numpy as np
import pytest
from . import timing as T, stream
from .test_fast import view


def test_clip_coverage_and_endpoints():
    clips = list(T.clips(range(110), 110))
    assert [len(x) for x in clips] == [17] * 4
    assert clips[0][0] == 0 and clips[-1][-1] == 109
    assert len(set(sum(clips, []))) == 68
    for n in (109, 111):
        with pytest.raises(ValueError):
            list(T.clips(range(n), 110))
    with pytest.raises(ValueError):
        list(T.clips([], 1))


def test_reference_rejects_modified_timed_results():
    s = stream.Reading("initial")
    x = [(15, 300, None)]
    with pytest.raises(ValueError, match="coverage"):
        T.verify(x, [s], [replace(s, reason="missing")])


def test_account_for_warmup_and_interruptions():
    fake = {k: [1_000_000, 10_000_000, 100_000_000, 200_000_000] for k in T.ARMS}
    fake["both"] = [1_000_000, 10_000_000, 20_000_000, 10_000_000]
    result = T.report([fake])
    assert result["paths"]["reference"]["over_100ms"] == 2
    assert result["paths"]["reference"]["over_200ms"] == 1
    assert result["paths"]["reference"]["initial"]["median_ms"] == 1.0
    assert result["paths"]["reference"]["mean_per_increment_ms"] == pytest.approx(
        311.0 / 3
    )
    assert result["faster"]["both"] == 1 and result["ratios"]["both"] == pytest.approx(
        311 / 41
    )


def test_order_and_caches():
    pytest.importorskip("_stereo_window")
    T.opencv.serial()
    a = view(173)
    frames = [
        (
            i,
            100000 * i + 1,
            replace(
                a, left=np.roll(a.left, i, axis=0), right=np.roll(a.right, i, axis=0)
            ),
        )
        for i in range(6)
    ]
    doc, ns = T.trial(frames, 1)
    assert doc["order"][0] == "masked" and len(ns["reference"]) == 6
    assert doc["accepted"] >= 3
    for key in T.ARMS:
        assert doc["outputs"][key]["worst"]["origin"] < 1.0e-7
    assert doc["outputs"]["reference"]["output"] == doc["outputs"]["masked"]["output"]
