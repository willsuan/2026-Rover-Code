"""Block-level recovery is separate from independent reproduction."""

from __future__ import annotations

from dataclasses import replace
import numpy as np
import pytest

from rover_replay.records import canonical, parse
from .blocks import Archive


def check(arrays, count):
    if (
        set(arrays) != {"u"}
        or arrays["u"].dtype != np.dtype("f8")
        or arrays["u"].shape != (count, 2)
    ):
        raise ValueError("study shape")


def produce(i):
    return {"index": i}, {"u": np.array([i, 0.5])}


@pytest.fixture
def run(tmp_path):
    return Archive(tmp_path, dict(groups=5, chunk=2, seed=1), check)


def test_partial_write_resume_then_recompute(run):
    calls = []

    def create(i):
        calls.append(i)
        if len(calls) == 4:
            raise RuntimeError("interrupted")
        return produce(i)

    with pytest.raises(RuntimeError):
        run.publish(create)
    with pytest.raises(FileNotFoundError):
        list(run.read())
    key = run.publish(create)
    assert calls == [0, 1, 2, 3, 2, 3, 4]
    assert len(list(run.read())) == 5
    assert run.publish(create, verify=True) == key
    assert calls[-5:] == list(range(5))
    ((row, record),) = run.read(index=3)
    assert row == {"index": 3} and record["u"].tolist() == [3.0, 0.5]
    with pytest.raises(ValueError):
        list(run.read(index=5))
    with pytest.raises(ValueError):
        run.publish(
            lambda i: ({"index": i}, {"u": produce(i)[1]["u"] + 0.1}), verify=True
        )


@pytest.mark.parametrize(
    "part", ["payload", "index", "index_swap", "recipe", "manifest"]
)
def test_incomplete_or_changed_data_cannot_be_scored(run, part):
    run.publish(produce)
    a, b, _ = run.blocks()
    if part == "payload":
        a.payload.write_bytes(b.payload.read_bytes())
    if part == "index":
        a.index.write_bytes(a.index.read_bytes() + b" ")
    if part == "index_swap":
        a.index.write_bytes(b.index.read_bytes())
    if part == "recipe":
        run = replace(run, recipe=dict(run.recipe, seed=2))
    if part == "manifest":
        doc = parse(run.manifest.read_bytes())
        doc["chunks"].reverse()
        run.manifest.write_bytes(canonical(doc))
    with pytest.raises(ValueError):
        list(run.read())
    with pytest.raises(ValueError):
        run.publish(produce, verify=True)


def test_validate_index_and_shape_before_sealing(run):
    with pytest.raises(ValueError):
        run.publish(lambda i: produce(i + 1))
    with pytest.raises(ValueError):
        run.publish(lambda i: ({"index": i}, {"u": np.zeros(3)}))
    assert not run.manifest.exists()
