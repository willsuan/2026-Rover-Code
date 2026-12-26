"""The reference timing path must reproduce the primary inference exactly."""

from dataclasses import replace

import numpy as np
import pytest

from . import evaluate, memory, render
from .cpu import benchmark, predict
from .test_filter import models
from .test_geometry import plane


def test_timing_inputs_reproduce_primary_predictions():
    previous, current = plane(), plane(2)
    history = memory.update(previous, None)
    package = models()
    primary = render.form(history, current.left, package)
    engine = predict.Reference(package["temporal"])
    output = engine.predict(history, current.left)
    np.testing.assert_array_equal(output.image, primary.images["temporal"])
    np.testing.assert_array_equal(output.scale, primary.scale["temporal"])
    expected = dict(
        status="ok",
        inliers=primary.step.pose.inliers,
        **evaluate.scores(primary, current.right),
    )
    pair = dict(reference=engine, native=engine)
    updated, error, elapsed = benchmark.pair(
        history, current, pair, list(pair), expected
    )
    assert np.array_equal(updated.pair.right, current.right)
    assert not error["byte_changes"] and not error["peak"]
    numbers, timing = benchmark.summarize([error], [elapsed])
    assert numbers["paired"] == 1 and numbers["pixels"] == current.left.size
    assert min(timing["prediction"]["cpu_ms"]["p50"]) > 0
    with pytest.raises(ValueError, match="roundoff"):
        benchmark.compare(
            output, replace(output, image=output.image + 1), current.right, expected
        )
    with pytest.raises(ValueError, match="support"):
        benchmark.compare(
            output,
            replace(output, scale=np.zeros_like(output.scale)),
            current.right,
            expected,
        )
    with pytest.raises(ValueError, match="too many"):
        benchmark.summarize([dict(error, byte_changes=100)], [elapsed])


def test_survey_uses_the_saved_pose_order_and_gaps():
    from .position import increments

    primary = dict(
        section=20,
        model="test",
        rows=[
            dict(index=5, status="start"),
            dict(index=6, status="gap"),
            dict(index=7, status="ok"),
            dict(index=8, status="lost", reason="tracks"),
        ],
    )
    matrix = np.eye(4).tolist()
    checked = dict(
        section=20, model="test", frames=[dict(index=7, previous_from_current=matrix)]
    )
    records = increments(primary, checked)
    assert not records[0]["methods"]["camera"]["accepted"]
    assert records[1]["methods"]["camera"]["transform"] == matrix
    assert records[2]["methods"]["camera"]["reason"] == "tracks"
    checked["frames"][0]["index"] += 1
    with pytest.raises(ValueError, match="order"):
        increments(primary, checked)
