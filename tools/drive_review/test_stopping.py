"""Both sides of a selected stop example must use the same clock and physics."""

import numpy as np
import pytest

pytest.importorskip("mujoco")
pytest.importorskip("_swept_clearance")
from . import stopping as s  # noqa: E402


@pytest.fixture(scope="module")
def pairs():
    return s.create()


def test_zeroed_demands_retain_prefix(pairs):
    assert pairs["sample"] == 20 and pairs["threshold"] == 1
    assert pairs["delay"] == [0, 100, 200, 400]
    for case in pairs["cases"]:
        ref, *cuts = case["runs"]
        stamp = case["signal"]["ms"]
        assert all(g > 0 for _, g in case["signal"]["observed"][:-1])
        assert case["signal"]["observed"][-1] == (stamp, case["signal"]["gap"])
        assert case["signal"]["gap"] <= 0
        assert ref["cut"] is None and ref["servo"] == [None, None]
        for delta, run in zip(pairs["delay"], cuts, strict=True):
            assert len(run["poses"]) == 411 and len(run["requests"]) == 410
            t = run["cut"]
            i = t // 20
            assert t == stamp + delta
            assert run["poses"][: i + 1] == ref["poses"][: i + 1]
            assert run["requests"][:i] == ref["requests"][:i]
            assert not np.any(np.array(run["requests"])[i:, :2])
            assert run["travel"] == pytest.approx(
                run["motion"][-1][4] - run["motion"][i][4], abs=1.1e-6
            )
            assert all(v >= t for v in run["servo"])
            assert (run["impacts"][0]["ms"] if run["impacts"] else None) == run[
                "contact"
            ]["first_ms"]


def test_contact_and_cost(pairs):
    b, d = pairs["cases"]
    assert [r["contact"]["first_ms"] for r in b["runs"]] == [
        3802,
        None,
        None,
        3816,
        3802,
    ]
    assert [r["contact"]["first_ms"] for r in d["runs"]] == [
        None,
        3558,
        3072,
        3046,
        3102,
    ]
    assert b["runs"][1]["endpoint"]["error"] > 1.4
    assert b["runs"][1]["servo"] == [3520, 3540]
    assert d["runs"][0]["endpoint"]["error"] < 0.032
    assert d["runs"][1]["servo"] == [2520, 2560]
    assert d["runs"][1]["travel"] == pytest.approx(0.328, abs=0.001)
    assert d["runs"][0]["motion"][150][2] < -0.21
    assert d["runs"][1]["motion"][150][2] > 0


def test_millisecond_grid(pairs):
    rows = pairs["grid"]["rows"]
    assert len(rows) == 66
    assert len(set((r["road"], r["change"], r["step"]) for r in rows)) == 66
    assert all(len(r["delays"]) == 31 for r in rows)
    d = next(
        r
        for r in rows
        if r["road"] == "D/172" and r["step"] == 2 and r["change"] == "y_plus"
    )
    assert d["original"] is None
    assert [i * 20 for i, m in enumerate(d["delays"]) if m is not None] == list(
        range(80, 441, 20)
    )
