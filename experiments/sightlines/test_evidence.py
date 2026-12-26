"""Small deterministic checks against the reviewed synthetic geometry."""

from __future__ import annotations

from math import hypot
from pathlib import Path

import numpy as np
import pytest

from rover_replay.records import digest, parse
from .limit import GEOMETRY, RADII, GAP, summary
from .decode import LIMIT
from .shadow import Sight

SOURCE = Path(__file__).with_name("data")


def frozen(name, hash_value):
    raw = (SOURCE / (name + ".json")).read_bytes()
    assert digest(raw) == hash_value
    data = parse(raw)
    assert data["scope"] == "synthetic" and data["post_hoc"] and not data["approval"]
    return data


def test_no_skipped_eyes_or_starts():
    geometry = frozen("geometry", GEOMETRY)
    report = frozen("limits", LIMIT)
    assert len(geometry["items"]) == 46 and len(report["items"]) == 88
    eye_rows = iter(report["items"])
    pairs = set()
    for scene in geometry["items"]:
        key = (scene["part"], scene["index"])
        assert key not in pairs
        pairs.add(key)
        selected = []
        for test in scene["tests"]:
            row = next(eye_rows)
            assert (row["part"], row["index"]) == key
            assert (test["eye"], test["code"]) == (row["eye"], row["code"])
            solver = Sight.build(
                scene["boxes"], test["camera"], test["corners"], test["code"]
            )
            if row["selected"]:
                selected.append((test["eye"], test["code"]))
                assert row["requested"] == pytest.approx(
                    solver.fixed(scene["request"]["shift_mm"]), abs=1e-10
                )
            last = 1
            for radius, result in zip(RADII, row["options"], strict=True):
                assert (
                    result["radius"] == radius
                    and hypot(*result["shift"]) <= radius + 1e-8
                )
                assert 0 <= result["prior"] <= result["lower"] <= result["value"] + 1e-9
                assert result["value"] <= result["upper"] <= last + 1e-9
                assert result["upper"] - result["lower"] <= GAP
                assert solver.fixed(result["shift"]) == pytest.approx(
                    result["value"], abs=1e-9
                )
                n, d = result["rays"]
                assert 0 <= n <= d == test["cells"] * 1024
                assert abs(n / d - result["value"]) < 0.001
                last = result["upper"]
        assert selected == [(scene["request"]["eye"], scene["request"]["code"])]
    assert next(eye_rows, None) is None


def test_full_counts():
    report = frozen("limits", LIMIT)
    count = 0
    for part, expected in [
        ("matched", [43, 35, 19, 8]),
        ("appearance", [43, 31, 22, 17]),
    ]:
        values = summary([r for r in report["items"] if r["part"] == part])
        for a, b in zip(values, report["summary"][part], strict=True):
            np.testing.assert_allclose(a.pop("mean"), b.pop("mean"), atol=1e-12, rtol=0)
            assert a == b
            count += a["rays"]
        assert values[1]["lower"] == values[1]["upper"] == expected
    assert count == 8306688


@pytest.mark.parametrize("part,index", [("matched", 122), ("appearance", 83)])
def test_recover_lens_opportunity(part, index):
    record = next(
        s
        for s in frozen("geometry", GEOMETRY)["items"]
        if (s["part"], s["index"]) == (part, index)
    )
    test = record["tests"][0]
    model = Sight.build(record["boxes"], test["camera"], test["corners"], test["code"])
    if index == 122:
        assert model.optimize(200)["lower"] > 0.999999
    else:
        assert model.fixed() > 0.015
        assert model.optimize(50, gap=GAP)["upper"] < 0.0004


def test_extra_exposures_keep_unfavorable_outcome():
    from .decode import compare

    result = frozen(
        "decode", "97033bd4482c93526141d478e7fc9df4ede33b83c3cb7b902abc953b4c2aac2f"
    )
    assert result["limits"] == LIMIT
    items = result["items"]
    assert len(items) == 46
    for part, summary_row in result["summary"].items():
        subset = [r for r in items if r["part"] == part]
        check = compare(subset)
        if subset:
            np.testing.assert_allclose(
                check.pop("mean"), summary_row.pop("mean"), rtol=0, atol=1e-12
            )
        assert check == summary_row
    assert result["summary"]["appearance"]["losses"]["translated"] == [17]
    assert result["summary"]["matched"]["readable"]["least_ink_hidden"] == []
    for row in items:
        assert set(row["digests"]) == {"repeat", "translated", "least_ink_hidden"}
        assert all(len(h) == 64 for h in row["digests"].values())
        assert row["hidden"][2] <= row["hidden"][1] + 1e-8
        assert hypot(*row["shifts"][1]) <= 50 + 1e-8
        for capture in row["captures"].values():
            error = capture["error_mm"]
            assert capture["readable"] == (error is not None and error <= 1.5)
