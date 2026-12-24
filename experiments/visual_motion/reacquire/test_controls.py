"""Ablation study and timing checks."""

from types import SimpleNamespace
import pytest
from study_io import opencv
from . import score_projected as score, timing


def test_count_declines_and_pair_outcomes():
    stay = dict(declined=True, success=False, strike=False, unsettled=False, end_m=0.8)
    arrival = dict(stay, declined=False, success=True, end_m=0.02)
    miss = dict(arrival, success=False, strike=True, end_m=0.23)
    rows = {k: [stay, arrival, miss] for k in score.ARMS}
    rows["projected"] = [stay, miss, arrival]
    d = score.summarize(rows)
    assert d["counts"]["projected"]["after_start_m"]["n"] == 2
    change = d["differences"]["selected"]
    assert change["drives"] == 3
    assert change["events"]["success"] == dict(added=[2], removed=[1])
    assert change["events"]["strike"] == dict(added=[1], removed=[2])
    rows["projected"][0] = arrival
    with pytest.raises(ValueError, match="declines differ"):
        score.summarize(rows)


def test_include_time_boundary():
    a = timing.report({"x": [19_999_999, 20_000_000, 100_000_000]})["x"]
    assert a["at20ms"] == 2 and a["at100ms"] == 1


def test_serial_check_does_not_confuse_request_with_report(monkeypatch):
    calls = []
    fake = SimpleNamespace(
        setNumThreads=calls.append,
        getNumThreads=lambda: 10,
        __version__="test",
        getBuildInformation=lambda: "  Parallel framework: GCD\n",
    )
    monkeypatch.setattr(opencv, "cv2", fake)
    with pytest.raises(RuntimeError, match="serial"):
        opencv.serial()
    assert calls == [0]
    fake.getNumThreads = lambda: 1
    assert opencv.serial() == dict(
        opencv="test", framework="GCD", requested=0, reported=1
    )
