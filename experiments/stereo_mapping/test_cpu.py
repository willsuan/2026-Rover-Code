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
