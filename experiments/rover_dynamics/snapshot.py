"""Read inertial and joint parameters from the pinned team simulation export.

The input is a placeholder export. Read numeric fields without processing
macros, resolving mesh paths or invoking a simulator.
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path
from xml.etree import ElementTree as ET

from rover_replay.records import digest, parse, seal

ROOT = Path(__file__).parent
REVISION = "9cb190e44cbf6a16f991964972748a74277fcf3a"
INPUTS = {
    "ros2_ws/src/rover_description/urdf/rover.urdf": "8511d87c70372d4b6daac7d574afc6e8fcdd53bad0a6a7f89616efc256a94193",
    "ros2_ws/src/simulation/urdf/rover_gazebo.xacro": "9b63ec2f998ef11d6ab306f34ffbd3dda50d3eb4baf07e90389b4e1cf01d25f1",
}
WHEEL_BODIES = tuple(
    f"wheel_{location}_{side}"
    for side in ("left", "right")
    for location in ("front", "middle", "rear")
)


def vector(text):
    return list(map(float, text.split()))


def extract(urdf, gazebo):
    for source, expected in zip((urdf, gazebo), INPUTS.values(), strict=True):
        if digest(source) != expected:
            raise ValueError("unrecognized placeholder export")
    robot = ET.fromstring(urdf)
    extra = ET.fromstring(gazebo)
    links = {}
    for body in robot.findall("link"):
        inertial = body.find("inertial")
        inertia = inertial.find("inertia")
        links[body.get("name")] = dict(
            com=vector(inertial.find("origin").get("xyz")),
            kg=float(inertial.find("mass").get("value")),
            inertia=[
                float(inertia.get(k))
                for k in ("ixx", "iyy", "izz", "ixy", "ixz", "iyz")
            ],
        )
    for joint in robot.findall("joint"):
        origin = joint.find("origin")
        if vector(origin.get("rpy")) != [0, 0, 0] or vector(
            joint.find("axis").get("xyz")
        ) != [0, 1, 0]:
            raise ValueError("unhandled joint frame")
        limit = joint.find("limit")
        child = joint.find("child").get("link")
        links[child].update(
            xyz=vector(origin.get("xyz")),
            parent=joint.find("parent").get("link"),
            damping=float(joint.find("dynamics").get("damping")),
        )
        if joint.get("type") == "revolute":
            links[child]["limits"] = [float(limit.get(k)) for k in ("lower", "upper")]
    wheel_sizes = {
        (float(c.get("radius")), float(c.get("length")))
        for c in robot.findall("./link/collision/geometry/cylinder")
    }
    ((radius, width),) = wheel_sizes
    diff = extra.find("./gazebo/plugin[@name='rover::RockerDifferential']")
    stiffness = {
        float(
            extra.find(
                f"./gazebo[@reference='rocker_{side}_joint']/springStiffness"
            ).text
        )
        for side in ("left", "right")
    }
    (spring,) = stiffness
    return dict(
        version="placeholder-v1",
        revision=REVISION,
        inputs=INPUTS,
        links=links,
        wheel=dict(radius=radius, width=width),
        differential=dict(
            spring=spring,
            **{
                k: float(diff.find(k).text)
                for k in ("ratio", "stiffness", "damping", "max_torque")
            },
        ),
    )


def encode(model):
    return (
        json.dumps(model, allow_nan=False, sort_keys=True, indent=2) + "\n"
    ).encode()


def read(raw=None):
    raw = (ROOT / "placeholder.json").read_bytes() if raw is None else raw
    if (
        digest(raw)
        != "52d7d44f614bd8cc96c9d6077de1cb51ac22ffc390f803e9eebaaf0c1b8e739d"
    ):
        raise ValueError("changed fixture parameters")
    return parse(raw)


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("urdf", type=Path)
    p.add_argument("gazebo", type=Path)
    p.add_argument("--output", type=Path)
    a = p.parse_args()
    raw = encode(extract(a.urdf.read_bytes(), a.gazebo.read_bytes()))
    if a.output:
        seal(a.output, raw)
    else:
        read(raw)
    print(digest(raw))


if __name__ == "__main__":
    main()
