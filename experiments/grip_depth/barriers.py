"""Controlled, solid obstructions for matched rendering and contact trials.

This generator and conversion into the physics frame are evaluator-only.
"""

from __future__ import annotations
import math
import numpy as np

from rover_replay.manip.gripper import Block

CASES = ("empty", "distant", "near", "tall", "rear", "pinch")


def layout(seed, case):
    """Each box is relative to nominal handle center, positive side to the right."""
    if case not in CASES:
        raise ValueError("barrier case")
    if case == "empty":
        return ()
    rng = np.random.default_rng(seed + 9027018)
    sign = 1 if rng.random() > 0.5 else -1

    def barrier(direction, along, inner, height, length):
        width = rng.uniform(0.009, 0.027)
        return tuple(
            map(float, (along, direction * (inner + width / 2), length, width, height))
        )

    inner = rng.uniform(0.021, 0.033)
    height = rng.uniform(0.015, 0.038)
    length = rng.uniform(0.012, 0.038)
    if case == "distant":
        return (
            barrier(
                sign,
                rng.uniform(-0.035, 0.035),
                rng.uniform(0.065, 0.10),
                height,
                length,
            ),
        )
    if case == "rear":
        return (barrier(sign, rng.uniform(-0.033, -0.005), inner, height, length),)
    if case == "pinch":
        return (
            barrier(sign, 0.010, inner, height, 0.080),
            barrier(-sign, 0.021, rng.uniform(0.022, 0.032), height, 0.064),
        )
    if case == "tall":
        height = rng.uniform(0.050, 0.069)
    return (barrier(sign, rng.uniform(0.016, 0.044), inner, height, length),)


def physical(center, yaw, barriers):
    c, s = math.cos(yaw), math.sin(yaw)
    return tuple(
        Block(
            center[0] + along * c + side * s,
            center[1] + along * s - side * c,
            yaw,
            length,
            width,
            height,
        )
        for along, side, length, width, height in barriers
    )
