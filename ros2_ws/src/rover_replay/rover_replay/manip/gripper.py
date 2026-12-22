"""Independent rigid-body grasp fixture with two driven jaws and a free load.

The test tool is a small inert block with a rectangular handle. Its mass,
friction, dimensions and mount are illustrative. No weld, equality constraint
or direct position update keeps the object between the jaws.
"""

from __future__ import annotations

from dataclasses import dataclass, replace
import math
from xml.etree import ElementTree as ET

import numpy as np

from .arm import Target
from .calibration import hidden_model
from .physics import xml
from .reach import Workspace

TABLE = 0.260
HEIGHT = 0.016
CLOSED = 0.026


def _numbers(values):
    return " ".join(map(str, values))


@dataclass(frozen=True, slots=True)
class Block:
    """A fixed rectangular obstacle on the support. All extents are full metres."""

    x: float
    y: float
    yaw: float
    length: float
    width: float
    height: float

    def __post_init__(self):
        if not (
            0.18 <= self.x <= 0.85
            and -0.41 <= self.y <= 0.41
            and math.isfinite(self.yaw)
            and 0.005 <= self.length <= 0.12
            and 0.005 <= self.width <= 0.12
            and 0.005 <= self.height <= 0.100
        ):
            raise ValueError("obstacle dimensions")


def fixture_xml(item, angle, mass, width, friction, dt, *, tool=False, blocks=()):
    arm = replace(hidden_model(), zero=(0.0,) * 4)
    root = ET.fromstring(xml(arm, 0.0, dt))
    root.set("model", "virtual-transfer")
    root.find("option").attrib.update(cone="elliptic", impratio="5")
    world = root.find("worldbody")
    world.remove(world.find("body[@name='switch']"))
    probe = world.find(".//body[@name='probe']")
    probe.remove(probe.find("geom[@name='finger']"))
    probe.find("geom").set("fromto", f"0 0 0 {arm.tool - 0.038} 0 0")
    ET.SubElement(
        probe,
        "geom",
        type="box",
        pos=f"{arm.tool - 0.038} 0 0",
        size=".006 .050 .023",
        name="bridge",
        contype="8",
        conaffinity="16",
        mass=".060",
    )
    for sign, name in ((1, "left"), (-1, "right")):
        body = ET.SubElement(
            probe, "body", name=name, pos=f"{arm.tool - 0.009} {sign * 0.039} 0"
        )
        ET.SubElement(
            body,
            "joint",
            name=name + "_slide",
            type="slide",
            axis=f"0 {-sign} 0",
            damping="1.2",
            armature=".001",
            range="0 .031",
        )
        ET.SubElement(
            body,
            "geom",
            name=name + "_pad",
            type="box",
            size=".019 .004 .022",
            mass=".025",
            friction=f"{friction} .002 .0001",
            condim="4",
            contype="1",
            conaffinity="6",
            solref=".004 1",
        )
        ET.SubElement(
            root.find("actuator"), "position", joint=name + "_slide", kp="1200", kv="6"
        )
    ET.SubElement(
        world,
        "geom",
        name="table",
        type="box",
        size=".430 .500 .017" if tool else ".255 .430 .017",
        pos=f".515 0 {TABLE - 0.017}",
        contype="4",
        conaffinity="3",
        friction=".55 .001 .0001",
        solref=".004 1",
    )
    if (
        not isinstance(blocks, tuple)
        or len(blocks) > 12
        or any(not isinstance(b, Block) for b in blocks)
    ):
        raise ValueError("fixed obstacles")
    for i, b in enumerate(blocks):
        ET.SubElement(
            world,
            "geom",
            name=f"barrier_{i}",
            type="box",
            pos=_numbers((b.x, b.y, TABLE + b.height / 2)),
            size=_numbers((b.length / 2, b.width / 2, b.height / 2)),
            euler=f"0 0 {b.yaw}",
            contype="16",
            conaffinity="11",
            solref=".004 1",
        )
    block = ET.SubElement(
        world, "body", name="item", pos=_numbers(item), euler=f"0 0 {angle}"
    )
    ET.SubElement(block, "freejoint", name="load")
    ET.SubElement(
        block,
        "geom",
        name="handle",
        type="box",
        size=f"{0.095 if tool else 0.078} {width / 2} {HEIGHT}",
        mass=str(mass * (0.61 if tool else 1.0)),
        friction=f"{friction} .002 .0001",
        condim="4",
        contype="2",
        conaffinity="5",
        solref=".004 1",
    )
    if tool:
        # Inertia approximation to the rendered tool, including a short stem
        # and an asymmetric block head. Both can hit the support or a pad.
        for name, position, size, fraction in (
            ("stem", ".134 0 -.0045", ".039 .009 .0115", 0.10),
            ("head", ".197 -.012 .0025", ".0275 .085 .0185", 0.29),
        ):
            ET.SubElement(
                block,
                "geom",
                name=name,
                type="box",
                pos=position,
                size=size,
                mass=str(mass * fraction),
                friction=f"{friction} .002 .0001",
                condim="4",
                contype="2",
                conaffinity="5",
                solref=".004 1",
            )
    return ET.tostring(root, encoding="unicode")


def pickup_path(arm, source, destination, angle, *, stand=0.083, turn=0.0, seat_m=0.0):
    """Analytic standoff, lift, carry, place and vertical withdrawal."""
    if not 0 <= seat_m <= 0.0075:
        raise ValueError("seat_offset")
    if not abs(turn) <= math.pi / 3:
        raise ValueError("wrist_turn")
    start = (0.0, 0.8, -1.6, -0.8, 0.0)
    workspace = Workspace()
    q = start
    path = []
    for center, dz in (
        (source, stand),
        (source, 0.0),
        (source, stand),
        (destination, stand),
        (destination, seat_m),
        (destination, stand),
    ):
        x, y, z = center
        roll = math.atan2(y, x) - angle - (turn if len(path) >= 3 else 0.0)
        target = Target((x, y, z + dz), (0.0, 0.0, -1.0), 0.0, roll)
        options = arm.solutions(target, q)
        if not options:
            raise ValueError("outside_fixture")
        step = options[0]
        if not workspace.sweep(arm, q, step):
            raise ValueError("blocked_fixture")
        if not 0.36 <= x <= 0.64 or abs(y) > 0.24 or abs(z - TABLE - HEIGHT) > 0.002:
            raise ValueError("bench_bounds")
        path.append(step)
        q = step
    return tuple(path)


class Gripper:
    def __init__(
        self,
        item,
        angle,
        q,
        *,
        mass=0.18,
        width=0.032,
        friction=0.8,
        dt=0.002,
        tool=False,
        blocks=(),
    ):
        import mujoco as mj

        self.mj = mj
        self.dt = dt
        self.model = mj.MjModel.from_xml_string(
            fixture_xml(
                item, angle, mass, width, friction, dt, tool=tool, blocks=blocks
            )
        )
        self.data = mj.MjData(self.model)
        self.offset = np.array((*hidden_model().zero, 0.0))
        self.data.qpos[:5] = np.array(q) + self.offset
        self.data.ctrl[:5] = self.data.qpos[:5]
        mj.mj_forward(self.model, self.data)
        self.pads = [self.model.geom(s + "_pad").id for s in ("left", "right")]
        self.obstacles = {
            self.model.geom(f"barrier_{i}").id for i in range(len(blocks))
        }
        self.bridge = self.model.geom("bridge").id
        self.obstacle_hit = None
        self.item = self.model.geom("handle").id
        self.table = self.model.geom("table").id
        self.tip = self.data.site("tip")
        self.load = self.data.body("item")
        self.parts = [
            self.model.geom(name).id
            for name in (("handle", "stem", "head") if tool else ("handle",))
        ]
        self.half = self.model.geom_size[self.parts].copy()
        self.peak_error = 0.0
        self.peak_roll_torque = 0.0
        self.peak_jaw_effort = 0.0
        self.vel_gain = np.array(
            [10.1 / 180.0, 13.1 / 240.0, 7.1 / 180.0, 1.9 / 48.0, 0.7 / 12.0]
        )
        self.f = np.zeros(6)
        self.grasp = None
        self.step_count = 0
        self.non_target_contact = False
        self.max_drift = 0.0
        self.highest = 0.0
        self.deck_samples = None

    @property
    def ms(self):
        return round(self.step_count * self.dt * 1000)

    def step(self, request, velocity=None, stabilize=False):
        d = self.data
        reference = request[:5] + self.offset
        d.ctrl[:5] = reference
        if velocity is not None:
            # Known damping and position gain of this virtual position servo.
            d.ctrl[:5] += self.vel_gain * velocity
        if stabilize:
            # Bounded extra roll correction. Always score against the unchanged
            # position reference, including during closure and detachment.
            e = reference[4] - d.qpos[4]
            d.ctrl[4] += max(-0.015, min(0.015, 1.5 * e))
        d.ctrl[5:] = request[5]
        d.qfrc_applied[:5] = d.qfrc_bias[:5]
        self.mj.mj_step(self.model, d)
        self.step_count += 1
        err = float(np.max(abs(d.qpos[:5] - reference)))
        self.peak_roll_torque = max(
            self.peak_roll_torque, float(abs(d.actuator_force[4]))
        )
        self.peak_error = max(self.peak_error, err)
        self.peak_jaw_effort = max(
            self.peak_jaw_effort,
            float(abs(d.actuator_force[5])),
            float(abs(d.actuator_force[6])),
        )
        if self.deck_samples is not None:
            # Evaluator only. Do not feed the simulated deck force to the arm.
            normal = 0.0
            for i, contact in enumerate(d.contact):
                a, b = contact.geom1, contact.geom2
                if (a == self.table and b in self.parts) or (
                    b == self.table and a in self.parts
                ):
                    self.mj.mj_contactForce(self.model, d, i, self.f)
                    normal += max(0.0, float(self.f[0]))
            self.deck_samples.append(normal)
        if self.obstacles:
            for contact in d.contact:
                a, b = contact.geom1, contact.geom2
                if a in self.obstacles or b in self.obstacles:
                    body = b if a in self.obstacles else a
                    self.non_target_contact = True
                    self.obstacle_hit = dict(
                        ms=self.ms, part=self.model.geom(body).name
                    )
                    raise ValueError("obstacle_contact")
        if not np.isfinite(d.qpos).all() or not math.isfinite(err) or err > 0.012:
            raise ValueError("tracking")
        for contact in d.contact:
            ga, gb = contact.geom1, contact.geom2
            if ga in self.pads or gb in self.pads:
                if self.item not in (ga, gb):
                    self.non_target_contact = True
                    raise ValueError(
                        "pad_hit_table"
                        if self.table in (ga, gb)
                        else "pad_hit_other_part"
                    )

    def sense(self):
        touching = [False, False]
        load_n = 0.0
        d = self.data
        for i, c in enumerate(d.contact):
            a, b = int(c.geom1), int(c.geom2)
            if self.item not in (a, b):
                continue
            other = b if a == self.item else a
            if other not in self.pads:
                continue
            side = self.pads.index(other)
            self.mj.mj_contactForce(self.model, d, i, self.f)
            touching[side] |= bool(self.f[0] > 0.05)
            world = c.frame.reshape(3, 3).T @ self.f[:3]
            load_n += world[2] if b == self.item else -world[2]
        lower = float(
            min(
                d.geom_xpos[self.parts, 2]
                - self.half @ abs(self.load.xmat.reshape(3, 3)[2])
            )
            - TABLE
        )
        delta = self.tip.xmat.reshape(3, 3).T @ (self.load.xpos - self.tip.xpos)
        drift = 0.0 if self.grasp is None else float(np.linalg.norm(delta - self.grasp))
        if all(touching):
            self.max_drift = max(self.max_drift, drift)
        self.highest = max(self.highest, lower)
        return dict(
            left=touching[0],
            right=touching[1],
            open=bool(max(d.qpos[5:7]) < 0.001 and not any(touching)),
            drift_m=drift,
            bottom_m=lower,
            load_n=float(max(0.0, load_n)),
            speed_m_s=float(np.linalg.norm(d.qvel[7:10])),
            tip_clear=bool(
                self.tip.xpos[2] - self.load.xpos[2] > 0.040 and not any(touching)
            ),
        )

    def anchor(self):
        self.grasp = self.tip.xmat.reshape(3, 3).T @ (self.load.xpos - self.tip.xpos)

    def motion(self, a, b, jaw0, jaw1, seconds):
        n = math.ceil(seconds / self.dt)
        t = np.arange(1, n + 1) / n
        origin = np.array((*a, jaw0))
        delta = np.array((*b, jaw1)) - origin
        return origin + (t**3 * (10 - 15 * t + 6 * t * t))[:, None] * delta
