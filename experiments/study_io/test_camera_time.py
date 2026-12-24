"""Validate the comparison independently of wall time."""

import pytest
from rover_replay.records import canonical, digest
from . import camera_time as T


def record(duration=10, value="same", order=1):
    outputs = {"method": value}
    return canonical(
        dict(
            scope="synthetic",
            n=1,
            rows=[
                dict(image="a", order=[order], ns={"method": duration}, outputs=outputs)
            ],
            outputs=digest(canonical([outputs])),
        )
    )


def test_compare_excludes_the_clock_only():
    assert T.compare_masks(record(), record(20)) == T.compare_masks(record(), record())
    for changed in (record(0), record(value="other"), record(order=2)):
        with pytest.raises(ValueError):
            T.compare_masks(record(), changed)
