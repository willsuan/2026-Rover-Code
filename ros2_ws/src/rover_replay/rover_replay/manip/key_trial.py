"""Simulated press/release task with independent measured switch travel.

Optional MuJoCo dependency. The panel dimensions, sensors, stiffness, gravity
compensation and all error budgets are hypothetical. There is no device adapter.
"""

from __future__ import annotations

from dataclasses import replace
from xml.etree import ElementTree as ET
import math

import numpy as np

from ..clock import Stamp
from ..records import natural
from .arm import Feedback, NAMES
from .calibration import calibrate, fixture, hidden_model
from .keyboard import KEYS, Panel, register
from .panel_scene import panel, render_pair
from .physics import xml
from .reach import Box, Interlock, Reach, Workspace, monitor, plan
from .typing_task import Stroke, Typing

FAULTS = (
    "none",
    "missing",
    "drift",
    "reference",
    "intervention",
    "tracking",
    "stuck",
    "display",
    "uncalibrated",
    "stale",
)
INITIAL = (0.0, 1.0, -1.45, 0.45, 0.0)


def vector(values):
    return " ".join(map(str, values))


def keyboard_xml(arm, board: Panel, dt=0.002):
    root = ET.fromstring(xml(arm, 0.0, dt))
    world = root.find("worldbody")
    prototype = world.find("body[@name='switch']")
    world.remove(prototype)
    for letter, uv in KEYS.items():
        body = ET.fromstring(ET.tostring(prototype))
        body.set("name", "key_" + letter)
        body.set("pos", vector(board.point(uv, 0.004)))
        joint = body.find("joint")
        joint.set("name", "travel_" + letter)
        joint.set("axis", vector(board.rotation[:, 2]))
        geom = body.find("geom")
        geom.set("size", ".008 .008 .004")
        geom.set("xyaxes", vector(board.rotation[:, :2].T.ravel()))
        world.append(body)
    return ET.tostring(root, encoding="unicode")


class Fixture:
    def __init__(self, board, arm, dt):
        import mujoco as mj

        actual = hidden_model()
        self.offset = np.array((*actual.zero, 0.0))
        self.arm = arm
        self.dt = dt
        self.mj = mj
        self.model = mj.MjModel.from_xml_string(
            keyboard_xml(replace(actual, zero=(0.0,) * 4), board, dt)
        )
        self.data = mj.MjData(self.model)
        self.data.qpos[:5] = INITIAL + self.offset
        mj.mj_forward(self.model, self.data)
        self.switches = np.zeros(len(KEYS), dtype=bool)
        self.hits = []
        self.peak = 0.0
        self.seq = 0
        self.max_travel = 0.0
        self.contacts = []
        self.tip_trace = []

    @property
    def ms(self):
        return 300 + round(self.data.time * 1000)

    def read(self, fault="none"):
        self.seq += 1
        q = self.data.qpos[:5] - self.offset
        if fault == "tracking":
            q[0] += 0.025
        return Feedback(
            Stamp(1, self.ms),
            self.seq,
            self.arm.calibration,
            NAMES,
            tuple(map(float, q)),
            (fault != "reference",) * 5,
            (0.0005,) * 5,
            "measured",
        )

    def segment(self, start, end, dwell, *, trace=False):
        """One stop-to-stop segment. Sense edges at every integration step."""
        a = np.array(start) + self.offset
        delta = np.array(end) - start
        duration = max(
            1.50 * self.arm.minimum_duration(start, end),
            1.875 * float(np.max(abs(delta))) / 0.155,
        )
        n = max(1, math.ceil(duration / self.dt))
        t = np.minimum(np.arange(1, n + 1 + round(dwell / self.dt)) / n, 1.0)
        targets = a + (t**3 * (10 - 15 * t + 6 * t**2))[:, None] * delta
        d = self.data
        travel = d.qpos[5:]
        for i, request in enumerate(targets):
            d.ctrl[:] = request
            d.qfrc_applied[:5] = d.qfrc_bias[:5]
            self.mj.mj_step(self.model, d)
            error = float(abs(d.qpos[:5] - request).max())
            if (
                not math.isfinite(error)
                or error > 0.012
                or not np.isfinite(travel).all()
            ):
                raise ValueError("following_error")
            self.peak = max(self.peak, error)
            peak = float(travel.max())
            self.max_travel = max(self.max_travel, peak)
            if trace and (i % 10 == 0 or i == len(targets) - 1):
                self.tip_trace.append([self.ms, *map(float, d.site("tip").xpos), peak])
            if peak >= 0.002:
                for k in np.flatnonzero((travel >= 0.002) & ~self.switches):
                    self.hits.append(tuple(KEYS)[k])
                    self.contacts.append([self.ms, self.hits[-1]])
                self.switches |= travel >= 0.002
            self.switches &= travel > 0.0001
            if peak > 0.006 or len(self.hits) > 1:
                raise ValueError("switch_travel")


def bow_bound(arm, a, b):
    """Upper bound on Euclidean tip deviation from its straight chord.

    Each link vector is a yaw rotation of a planar pitch rotation. Along a
    linear joint interpolation its second derivative norm is at most link
    length times (abs(delta yaw) + abs(delta accumulated pitch)) squared.
    Use the linear interpolation remainder on [0,1] for the sum. A quintic
    time change visits the same points.
    """
    yaw = abs(b[0] - a[0])
    pitch = 0.0
    curvature = 0.0
    for i, length in enumerate((arm.upper, arm.lower, arm.tool), 1):
        pitch += b[i] - a[i]
        curvature += length * (yaw + abs(pitch)) ** 2
    return curvature / 8


def shorten(arm, workspace, path):
    """Coalesce interior transit steps only when the changed path is clear."""
    if path.contact_index < 5:
        return path
    pre = path.points[1]
    # Keep a camera checkpoint about 8 mm from the panel. Retain the full
    # pre-contact standoff and retreat exactly along the validated path.
    near = path.points[path.contact_index - 2]
    for a, b in ((pre, near), (near, path.contact)):
        if bow_bound(arm, a, b) > 0.00065 or not workspace.sweep(arm, a, b):
            return path
    points = (path.points[0], pre, near, path.contact, near, pre)
    return Reach(
        path.generation,
        points,
        3,
        sum(arm.minimum_duration(a, b) for a, b in zip(points, points[1:])),
    )


def run(
    code: str, seed: int = 311, *, fault="none", dt=0.002, trace=False, dense=False
):
    if fault not in FAULTS or dt not in (0.001, 0.002):
        raise ValueError("fixture_setting")
    natural(seed)
    task = Typing(code, 1, announced=True, display="")
    board = panel(seed)
    arm = calibrate(fixture(seed + 444)).arm
    sim = Fixture(board, arm, dt)
    reference = Workspace()
    wall = Box((float(board.center[0] + 0.012), -0.22, 0.35), (0.70, 0.22, 0.62))
    workspace = Workspace((*reference.boxes, wall))
    report = []
    edges = []
    observations = []

    def observe(check):
        seq = 1 + len(observations)
        visible = board
        if check and fault == "drift":
            visible = replace(board, center=board.center + [0, 0.004, 0])
        pair = render_pair(
            visible,
            seed * 13 + seq,
            sim.ms - 20,
            seq,
            missing=check and fault == "missing",
        )
        if fault == "uncalibrated":
            pair = replace(pair, calibration="other")
        reg = register(pair, sim.ms, 1)
        observations.append(
            dict(
                ms=sim.ms,
                seq=seq,
                max_px=reg.max_px,
                held_px=reg.holdout_px,
                bound_m=reg.lateral_bound_m,
                max_key_error_m=max(
                    math.dist(reg.panel.point(p), visible.point(p))
                    for p in KEYS.values()
                ),
            )
        )
        return reg

    def lock(stop=False):
        return Interlock(
            1,
            Stamp(1, sim.ms),
            0,
            "probe",
            workspace.revision,
            True,
            True,
            True,
            stop=stop,
        )

    try:
        for i, letter in enumerate(code):
            begin = sim.ms
            goal = task.aim(begin, observe(False))
            path = plan(
                arm,
                workspace,
                sim.read("reference" if fault == "reference" else "none"),
                lock(),
                goal,
                sim.ms,
                1,
                "probe",
            )
            if not dense:
                path = shorten(arm, workspace, path)
            sim.hits = []
            sim.max_travel = 0.0
            for j, (a, b) in enumerate(zip(path.points, path.points[1:]), 1):
                if j == path.contact_index:
                    if sim.hits:
                        raise ValueError("early_contact")
                    task.reobserve(sim.ms, observe(True))
                at_check = j in (1, path.contact_index, len(path.points) - 1)
                sim.segment(a, b, 0.20 if at_check else 0.0, trace=trace)
                previous = sim.seq
                measured = sim.read(
                    "tracking" if fault == "tracking" and j == 1 else "none"
                )
                if fault == "stale" and j == 1:
                    measured = replace(measured, stamp=Stamp(1, sim.ms - 100))
                monitor(
                    arm,
                    workspace,
                    path,
                    j,
                    measured,
                    lock(j == 1 and fault == "intervention"),
                    sim.ms,
                    1,
                    "probe",
                    previous,
                )
                if j < path.contact_index and sim.hits:
                    raise ValueError("unexpected_contact")
            task.retreat(sim.ms)
            released = (
                fault != "stuck"
                and not bool(sim.switches.any())
                and float(abs(sim.data.qpos[5:]).max()) < 0.0001
            )
            shown = "".join(k for _, k in sim.contacts)
            stroke = Stroke(
                Stamp(1, sim.ms),
                i + 1,
                i,
                tuple(sim.hits),
                released,
                "?" if fault == "display" else shown,
            )
            report.append(
                dict(
                    start_ms=begin,
                    end_ms=sim.ms,
                    expected=letter,
                    segments=len(path.points) - 1,
                    pressed=stroke.pressed,
                    released=released,
                    display=stroke.display,
                    peak_m=sim.max_travel,
                )
            )
            task.confirm(sim.ms, stroke)
            edges.append([sim.ms, task.result])
    except ValueError as exc:
        task.abort(str(exc))

    return dict(
        scope="synthetic-stereo-and-contact",
        seed=seed,
        dt=dt,
        code=code,
        fault=fault,
        dense=dense,
        outcome=task.phase,
        reason=task.reason,
        confirmed=task.result,
        elapsed_ms=sim.ms - 300,
        peak_error_rad=sim.peak,
        strokes=report,
        contacts=sim.contacts,
        confirmed_at=edges,
        observations=observations,
        **(
            dict(
                tip_trace_ms_xyz_travel=sim.tip_trace,
                key_centers={k: board.point(p) for k, p in KEYS.items()},
            )
            if trace
            else {}
        ),
    )
