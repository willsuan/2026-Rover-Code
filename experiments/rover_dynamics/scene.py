"""An articulated six-wheel fixture with a compliant differential and finite torque.

See snapshot.py for the source of the kinematic and inertial parameters.
All contact, payload and electrical response values here are simulation choices.
"""

from __future__ import annotations

from dataclasses import dataclass
from xml.etree.ElementTree import Element, SubElement, tostring

import numpy as np

from rover_replay.records import finite
from .snapshot import read, WHEEL_BODIES


@dataclass(frozen=True)
class Patch:
    """Rigid top surface in the fixture world. Half dimensions in metres."""

    x: float
    y: float
    height: float
    half_length: float
    half_width: float
    friction: float

    def __post_init__(self):
        if (
            not finite(
                self.x,
                self.y,
                self.height,
                self.half_length,
                self.half_width,
                self.friction,
            )
            or abs(self.x) > 100
            or abs(self.y) > 100
            or not 0 < self.height <= 0.25
            or min(self.half_length, self.half_width) < 0.02
            or max(self.half_length, self.half_width) > 50
            or not 0.08 <= self.friction <= 2
        ):
            raise ValueError("terrain patch")


@dataclass(frozen=True)
class Contact:
    # Solver parameters, not tire properties. Reference values and
    # alternative regimes are exercised in the convergence experiment.
    time_s: float = 0.030
    lower: float = 0.18
    upper: float = 0.18
    friction_ratio: float = 0.075

    def __post_init__(self):
        if (
            not finite(self.time_s, self.lower, self.upper, self.friction_ratio)
            or not 0.01 <= self.time_s <= 0.08
            or not 0.05 <= self.lower <= self.upper <= 0.99
            or not 0.05 <= self.friction_ratio <= 5
        ):
            raise ValueError("contact settings")


@dataclass(frozen=True)
class Scene:
    step_ms: int = 2
    grip: float = 0.8
    torque_nm: float = 12
    velocity_gain: float = 4
    payload_kg: float = 0
    payload_xy: tuple[float, float] = (0, 0)
    linkage: bool = True
    patches: tuple[Patch, ...] = ()
    wheel: str = "cylinder"
    contact: Contact = Contact()

    def __post_init__(self):
        if (
            type(self.step_ms) is not int
            or self.step_ms not in (1, 2, 4)
            or len(self.payload_xy) != 2
            or not finite(
                self.grip,
                self.torque_nm,
                self.velocity_gain,
                self.payload_kg,
                *self.payload_xy,
            )
            or not 0.08 <= self.grip <= 2
            or not 1 <= self.torque_nm <= 40
            or not 0.5 <= self.velocity_gain <= 20
            or not 0 <= self.payload_kg <= 30
            or abs(self.payload_xy[0]) > 0.33
            or abs(self.payload_xy[1]) > 0.27
            or type(self.linkage) is not bool
            or len(self.patches) > 256
            or any(type(p) is not Patch for p in self.patches)
            or self.wheel not in ("cylinder", "sphere")
            or type(self.contact) is not Contact
        ):
            raise ValueError("fixture parameters")
        if any(
            abs(p.x) < p.half_length + 0.75 and abs(p.y) < p.half_width + 0.7
            for p in self.patches
        ):
            raise ValueError("keep initial settling area flat")


def _value(v):
    if isinstance(v, (tuple, list)):
        return " ".join(map(_value, v))
    return str(v)


def _add(node, tag, **values):
    return SubElement(node, tag, {k: _value(v) for k, v in values.items()})


def _floor(world, s):
    def contact(mu):
        return dict(
            contype=1,
            conaffinity=2,
            priority=1,
            condim=4,
            friction=(mu, 0.003, 0.0001),
            solref=(s.contact.time_s, 1),
            solimp=(s.contact.lower, s.contact.upper, 0.002),
        )

    _add(
        world,
        "geom",
        type="plane",
        name="ground",
        size=(0, 0, 1),
        rgba=(0.42, 0.35, 0.26, 1),
        **contact(s.grip),
    )
    for i, p in enumerate(s.patches):
        _add(
            world,
            "geom",
            type="box",
            name=f"patch_{i}",
            pos=(p.x, p.y, p.height * 0.5),
            size=(p.half_length, p.half_width, p.height * 0.5),
            rgba=(0.60, 0.49, 0.36, 1),
            **contact(p.friction),
        )


def _joint(body, name, spec, differential):
    settings = {}
    if "limits" in spec:
        settings["range"] = spec["limits"]
    if name.startswith("rocker"):
        settings["stiffness"] = differential["spring"]
    _add(
        body,
        "joint",
        name=name,
        type="hinge",
        axis=(0, 1, 0),
        damping=spec["damping"],
        **settings,
    )


def _body(parent, name, spec, model, scene):
    base = name == "base_link"
    body = _add(parent, "body", name=name, pos=(0, 0, 0.457) if base else spec["xyz"])
    _add(
        body, "inertial", mass=spec["kg"], pos=spec["com"], fullinertia=spec["inertia"]
    )
    if base:
        _add(body, "freejoint", name="root")
        _add(
            body,
            "geom",
            type="box",
            name="hull",
            size=(0.35, 0.30, 0.075),
            pos=(0, 0, 0.01),
            rgba=(0.15, 0.16, 0.17, 1),
        )
        if scene.payload_kg:
            load = _add(body, "body", name="payload", pos=(*scene.payload_xy, 0.15))
            _add(
                load,
                "geom",
                type="box",
                size=(0.11, 0.09, 0.06),
                mass=scene.payload_kg,
                rgba=(0.9, 0.69, 0.29, 1),
            )
    else:
        _joint(body, name, spec, model["differential"])
    if name in WHEEL_BODIES:
        radius = model["wheel"]["radius"]
        size = (
            (radius, 0.5 * model["wheel"]["width"])
            if scene.wheel == "cylinder"
            else radius
        )
        _add(
            body,
            "geom",
            type=scene.wheel,
            size=size,
            name="tire_" + name,
            quat=(1, 1, 0, 0),
            rgba=(0.08, 0.09, 0.1, 1),
        )
    for child, data in model["links"].items():
        if data.get("parent") != name:
            continue
        if not base:
            endpoint = list(data["xyz"])
            if child in WHEEL_BODIES:
                endpoint[1] = 0
            _add(
                body,
                "geom",
                type="capsule",
                size=0.025,
                name="arm_" + child,
                fromto=(0, 0, 0, *endpoint),
                rgba=(0.66, 0.68, 0.69, 1),
            )
        _body(body, child, data, model, scene)


def xml(scene: Scene):
    source = read()
    root = Element("mujoco", model="six-wheel-placeholder-v1")
    _add(root, "compiler", angle="radian", autolimits="true", inertiafromgeom="auto")
    _add(
        root,
        "option",
        timestep=scene.step_ms / 1000,
        gravity=(0, 0, -9.81),
        integrator="implicitfast",
        cone="elliptic",
        impratio=scene.contact.friction_ratio,
        solver="Newton",
        iterations=30,
        tolerance=1e-10,
    )
    default = _add(root, "default")
    _add(default, "geom", contype=2, conaffinity=1)
    world = _add(root, "worldbody")
    _floor(world, scene)
    _body(world, "base_link", source["links"]["base_link"], source, scene)
    act = _add(root, "actuator")
    # Four virtual channels. Front/middle share demand on each side, but
    # remain separate rotors with individual contact forces.
    for wheel in WHEEL_BODIES:
        _add(
            act,
            "velocity",
            name=wheel,
            joint=wheel,
            kv=scene.velocity_gain,
            forcerange=(-scene.torque_nm, scene.torque_nm),
        )
    if scene.linkage:
        d = source["differential"]
        tendon = _add(_add(root, "tendon"), "fixed", name="sum")
        _add(tendon, "joint", joint="rocker_left", coef=d["ratio"])
        _add(tendon, "joint", joint="rocker_right", coef=1)
        # qR + ratio*qL. Zero gain means no external control of this spring.
        _add(
            act,
            "general",
            name="linkage",
            tendon="sum",
            gainprm=0,
            biastype="affine",
            biasprm=(0, -d["stiffness"], -d["damping"]),
            forcerange=(-d["max_torque"], d["max_torque"]),
        )
    return tostring(root, encoding="unicode")


def compile_scene(scene: Scene):
    import mujoco as mj

    model = mj.MjModel.from_xml_string(xml(scene))
    if (model.nq, model.nv, model.nu) != (17, 16, 6 + int(scene.linkage)):
        raise ValueError("unexpected articulation")
    mass = sum(v["kg"] for v in read()["links"].values()) + scene.payload_kg
    if not np.isclose(mj.mj_getTotalmass(model), mass, rtol=1e-9):
        raise ValueError("mass mismatch")
    return model
