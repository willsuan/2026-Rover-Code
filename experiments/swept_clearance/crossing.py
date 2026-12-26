"""Measure actual articulated clearance in replayed solver states.

This post-drive diagnostic uses archived commands, never rounded commands
from the viewer. It cannot feed future information into a route decision.
"""

from __future__ import annotations

import argparse
from pathlib import Path

import numpy as np

from rover_replay.records import canonical, digest, parse, seal
from single_survey.link_gap import segment_gap
from stop_replay.recorder import Recorder

from . import drive, replay


class Probe(Recorder):
    """Save geometry exactly where the solver computed the contact forces."""

    def simulate(self, requests):
        self.points = []
        self.axes = []
        self.heading = []
        return super().simulate(requests)

    def contacts(self, samples, i, j):
        super().contacts(samples, i, j)
        state = self.data
        self.points.append(state.geom_xpos.copy())
        self.axes.append(state.geom_xmat[:, 2::3].copy())
        self.heading.append(state.body("base_link").xmat[[0, 3]].copy())


def tire(name, center, axis, size, half, forward, times):
    """Check lateral separation when the forward projections overlap."""
    if not name.endswith(("_left", "_right")):
        raise ValueError("unknown tire side")
    vector = forward if name.endswith("_left") else -forward
    lateral = np.column_stack((-vector[:, 1], vector[:, 0]))
    radius, width = size[:2]

    def project(direction):
        # Exact support of the arbitrarily tilted wheel cylinder.
        c = np.sum(axis[:, :2] * direction, axis=1)
        r = radius * np.sqrt(np.maximum(0.0, 1 - c**2)) + width * abs(c)
        box = np.abs(direction) @ half[:2]
        return np.sum(center[:, :2] * direction, axis=1), r + box

    x, extent = project(forward)
    y, span = project(lateral)
    active = np.flatnonzero(abs(x) <= extent)
    crosses = bool(len(active) and x[0] < -extent[0] and x[-1] > extent[-1])
    if not len(active):
        return dict(component=name, crossed=False, side_gap_m=None)
    gap = y - span
    i = active[gap[active].argmin()]
    return dict(
        component=name,
        crossed=crosses,
        first_ms=int(times[active[0]]),
        last_ms=int(times[active[-1]]),
        closest_ms=int(times[i]),
        side_gap_m=float(gap[i]),
    )


def links(segments, names, radius, box, half, times):
    """Minimum against a single obstacle over all solves and suspension shafts."""
    lower, upper = box - half, box + half
    gap, fraction, _ = segment_gap(segments.reshape(-1, 2, 3), lower, upper, radius)
    matrix = gap.reshape(-1, len(names))
    i, j = np.unravel_index(matrix.argmin(), matrix.shape)
    a, b = segments[i, j]
    axis_point = a + fraction.reshape(matrix.shape)[i, j] * (b - a)
    box_point = np.clip(axis_point, lower, upper)
    distance = np.linalg.norm(axis_point - box_point)
    point = (
        axis_point + (box_point - axis_point) * radius / distance if distance else None
    )
    return dict(
        component=names[j],
        ms=int(times.flat[i]),
        gap_m=float(matrix[i, j]),
        axis_m=[a.tolist(), b.tolist()],
        radius_m=radius,
        shaft_point_m=None if point is None else point.tolist(),
        box_point_m=box_point.tolist(),
        min_per_tick_m=matrix.min(axis=1)
        .reshape(times.shape)
        .min(axis=1)
        .round(6)
        .tolist(),
    )


def passage(m, box, centers, axes, forward, times):
    wheels = []
    for wheel in replay.viewer.WHEEL_BODIES:
        part = m.geom(f"tire_{wheel}")
        wheels.append(
            tire(
                part.name,
                centers[:, part.id] - box.pos,
                axes[:, part.id],
                part.size,
                box.size,
                forward,
                times.ravel(),
            )
        )
    return dict(
        straddled=all(w["crossed"] and w["side_gap_m"] > 1e-6 for w in wheels),
        tires=wheels,
    )


def inspect(course, raw, key):
    viewer = replay.viewer
    rig = Probe(course.ground, viewer.Motor(**course.motor))
    log = rig.simulate(raw["commands"])
    if log.key != key or not np.array_equal(log.contact.peak, raw["peak"]):
        raise ValueError("different physical drive")
    times = log.contact.times
    forward = np.stack(rig.heading)
    norm = np.linalg.norm(forward, axis=1, keepdims=True)
    if not (norm > 1e-6).all():
        raise ValueError("undefined forward axis")
    forward /= norm
    centers = np.stack(rig.points)
    axes = np.stack(rig.axes)
    m = rig.model
    ids = np.flatnonzero(m.geom_type == int(viewer.mj.mjtGeom.mjGEOM_CAPSULE))
    if not len(ids) or len(viewer.WHEEL_BODIES) != 6:
        raise ValueError("expected six tires and suspension capsules")
    radius = float(m.geom_size[ids[0], 0])
    if not np.all(m.geom_size[ids, 0] == radius):
        raise ValueError("expected uniform suspension radii")
    names = [m.geom(int(i)).name for i in ids]
    delta = axes[:, ids] * m.geom_size[ids, 1][None, :, None]
    segments = np.stack([centers[:, ids] - delta, centers[:, ids] + delta], axis=2)
    records = []
    for i, _ in enumerate(course.ground.patches):
        box = m.geom(f"patch_{i}")
        if not np.array_equal(box.quat, [1, 0, 0, 0]):
            raise ValueError("expected world-aligned obstacle")
        # Both frames are independent sufficient checks. During a turn,
        # projecting onto the road and onto the vehicle's heading can
        # give quite different bounds without an actual intersection.
        road = np.broadcast_to([1.0, 0.0], forward.shape)
        records.append(
            dict(
                obstacle=box.name,
                body=passage(m, box, centers, axes, forward, times),
                world=passage(m, box, centers, axes, road, times),
                nearest=links(segments, names, radius, box.pos, box.size, times),
            )
        )
    return records


def build(setup, root, data):
    doc = parse(data)
    if (
        doc["format"] != "swept-clearance-view-1"
        or doc["scope"] != "synthetic"
        or doc["residuals"] != setup.key
        or doc["stepMs"] != 2
        or doc["sampleMs"] != 20
    ):
        raise ValueError("expected matching synthetic replay")
    cases = []
    for clip in doc["courses"]:
        block, index = clip["block"], clip["index"]
        label = f"{block}/{index}"
        recipe, _, arrays, source = replay.fetch(setup, root, label)
        if (
            source != doc["sources"].get(block)
            or recipe["seed"] != clip["seed"]
            or recipe["part"] != clip["part"]
            or [r["id"] for r in clip["runs"]] != ["selected", "candidate"]
        ):
            raise ValueError("changed replay source")
        c, _ = drive.previous.S.course(clip["seed"], recipe["part"], index)
        runs = []
        for r in clip["runs"]:
            j = recipe["arms"].index(r["id"])
            raw = {k: v[j] for k, v in arrays.items()}
            runs.append(
                dict(id=r["id"], key=r["key"], obstacles=inspect(c, raw, r["key"]))
            )
        cases.append(dict(id=label, runs=runs))
    return dict(
        format="swept-crossing-1",
        scope="synthetic",
        source=digest(data),
        sample_ms=20,
        solve_ms=2,
        cases=cases,
    )


def main():
    p = argparse.ArgumentParser(description=__doc__)
    drive.arguments(p)
    p.add_argument("replay", type=Path)
    p.add_argument("report", type=Path)
    p.add_argument("--verify", action="store_true")
    args = p.parse_args()
    data = (
        canonical(build(drive.Setup.open(args), args.out, args.replay.read_bytes()))
        + b"\n"
    )
    if args.verify:
        if data != args.report.read_bytes():
            raise ValueError("changed obstacle crossings")
    else:
        seal(args.report, data)
    print(digest(data))


if __name__ == "__main__":
    main()
