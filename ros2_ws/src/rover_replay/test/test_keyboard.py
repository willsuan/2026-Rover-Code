"""Stereo, physical contact and hands-off witness tests."""

from dataclasses import replace
import math

import numpy as np
import pytest

from rover_replay.clock import Stamp
from rover_replay.manip.keyboard import Panel, KEYS, Registration, register
from rover_replay.manip.panel_scene import panel, render_pair
from rover_replay.manip.typing_task import Stroke, Typing


@pytest.mark.parametrize("seed", [0, 7, 214, 999])
def test_held_marker_and_stereo(seed):
    board = panel(seed)
    fitted = register(render_pair(board, seed), 320, 1)
    assert (
        max(math.dist(fitted.panel.point(q), board.point(q)) for q in KEYS.values())
        < 0.0005
    )
    assert fitted.capture == Stamp(1, 300, 2)
    assert fitted.holdout_px < 1.7
    assert fitted.lateral_bound_m < 0.003
    fitted.validate(367, 1, 0)
    with pytest.raises(ValueError):
        fitted.validate(368, 1, 0)
    with pytest.raises(ValueError):
        fitted.validate(330, 1, 1)
    with pytest.raises(ValueError):
        replace(fitted, rms_px=math.nan).validate(330, 1, 0)


@pytest.mark.parametrize(
    "bad",
    [
        "missing",
        "swapped",
        "old",
        "wrong-clock",
        "future",
        "skew",
        "rig",
        "float",
        "flat",
        "reversed",
    ],
)
def test_no_partial_panels(bad):
    x = render_pair(panel(5), 8, missing=bad == "missing", swapped=bad == "swapped")
    pair = {
        "skew": replace(x, first=Stamp(1, 289)),
        "future": replace(x, first=Stamp(1, 321)),
        "wrong-clock": replace(x, first=Stamp(2, 300)),
        "rig": replace(x, calibration="unknown"),
        "float": replace(x, left=x.left.astype(float)),
        "flat": replace(x, right=x.left),
        "reversed": replace(x, left=x.right, right=x.left),
    }.get(bad, x)
    with pytest.raises(ValueError):
        register(pair, 368 if bad == "old" else 320, 1)


def test_transform_validation_and_no_aliasing():
    base = panel(4)
    mat = base.rotation.copy()
    checked = Panel(mat, base.center)
    mat *= 0
    assert not np.allclose(checked.rotation, mat)
    with pytest.raises(ValueError):
        Panel(mat, base.center)
    with pytest.raises(ValueError):
        Panel(-base.rotation, base.center)


@pytest.mark.parametrize(
    "code,announced,display",
    [
        ("D2E", True, ""),
        ("AA", True, ""),
        ("abcdef", True, ""),
        ("ABCDEFG", True, ""),
        ("XYZ", False, ""),
        ("XYZ", True, "X"),
    ],
)
def test_attempt_start(code, announced, display):
    with pytest.raises(ValueError):
        Typing(code, 1, announced=announced, display=display)


def observation(ms, seq):
    return Registration(panel(5), Stamp(1, ms), seq, 0.1, 0.2, 0.3, 0.002)


def ready():
    x = Typing("AAX", 1, announced=True, display="")
    x.aim(320, observation(300, 1))
    x.reobserve(500, observation(480, 2))
    x.retreat(800)
    return x


@pytest.mark.parametrize(
    "diff",
    [
        dict(pressed=()),
        dict(pressed=("S",)),
        dict(pressed=("A", "A")),
        dict(index=True),
        dict(index=1),
        dict(display="AA"),
        dict(released=False),
        dict(stamp=Stamp(1, 790)),
        dict(sequence=0),
        dict(stamp=Stamp(2, 801)),
    ],
)
def test_confirm_needs_new_stroke_and_exact_prefix(diff):
    x = ready()
    with pytest.raises(ValueError):
        x.confirm(810, replace(Stroke(Stamp(1, 803), 1, 0, ("A",), True, "A"), **diff))
    assert x.phase == "aborted" and not x.result and x.reason == "witness"
    with pytest.raises(ValueError):
        x.aim(900, observation(880, 3))
    assert x.reason == "witness"


def test_repeated_letter_cannot_reuse_seq():
    x = ready()
    x.confirm(810, Stroke(Stamp(1, 803), 1, 0, ("A",), True, "A"))
    x.aim(900, observation(890, 3))
    x.reobserve(980, observation(960, 4))
    x.retreat(1100)
    with pytest.raises(ValueError):
        x.confirm(1110, Stroke(Stamp(1, 1100), 1, 1, ("A",), True, "AA"))
    assert x.phase == "aborted" and x.result == "A"


def test_board_cannot_move_or_repeat_between_transit_and_press():
    for second in (observation(350, 1), replace(observation(350, 2), panel=panel(200))):
        x = Typing("BAD", 1, announced=True, display="")
        x.aim(330, observation(310, 1))
        with pytest.raises(ValueError):
            x.reobserve(370, second)
        assert x.phase == "aborted"


@pytest.mark.parametrize(
    "fault",
    [
        "none",
        "drift",
        "missing",
        "intervention",
        "reference",
        "tracking",
        "uncalibrated",
        "stuck",
        "display",
    ],
)
def test_physical_switch_observations(fault):
    pytest.importorskip("mujoco")
    from rover_replay.manip.key_trial import run

    r = run("CUU", 311, fault=fault, trace=True)
    if fault == "none":
        assert r["outcome"] == "verified"
        assert len(r["observations"]) == 6
        assert [k for _, k in r["contacts"]] == list("CUU")
        assert len(r["tip_trace_ms_xyz_travel"]) > 10
        assert all(s["released"] and 0.002 <= s["peak_m"] < 0.006 for s in r["strokes"])
    else:
        assert r["outcome"] == "aborted" and not r["confirmed"]
        assert len(r["contacts"]) == int(fault in ("stuck", "display"))


def test_tip_chord_bound():
    from rover_replay.manip.arm import Model
    from rover_replay.manip.key_trial import bow_bound

    arm = Model()
    rng = np.random.default_rng(701)
    for _ in range(100):
        a = rng.uniform([-0.5, 0.4, -1.8, -0.1, -0.5], [0.5, 1.1, -1.1, 0.7, 0.5])
        b = a + rng.normal(0, 0.06, 5)
        x = np.array(arm.forward(tuple(map(float, a))).tip)
        y = np.array(arm.forward(tuple(map(float, b))).tip)
        for t in np.linspace(0.0, 1.0, 9):
            q = tuple(map(float, a + (b - a) * t))
            assert (
                math.dist(arm.forward(q).tip, x + (y - x) * t)
                <= bow_bound(arm, a, b) + 1e-13
            )


def test_dense_reference_and_stale_feedback():
    pytest.importorskip("mujoco")
    from rover_replay.manip.key_trial import run

    dense = run("CUU", dense=True)
    fast = run("CUU")
    assert fast["confirmed"] == dense["confirmed"] == "CUU"
    assert fast["elapsed_ms"] < 0.8 * dense["elapsed_ms"]
    assert fast["strokes"][0]["segments"] < dense["strokes"][0]["segments"]
    stopped = run("CUU", fault="stale")
    assert stopped["outcome"] == "aborted" and not stopped["contacts"]
