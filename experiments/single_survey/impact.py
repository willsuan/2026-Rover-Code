"""Replay physical contacts after scoring. Hidden geometry never enters a controller."""

from __future__ import annotations

import argparse
from collections import Counter
from pathlib import Path
import math

import mujoco as mj
import numpy as np

from contact_study.instrumented import Inspector
from contact_study.replay import THRESHOLD_N
from corridor_study import surface
from rover_dynamics.run import Motor
from rover_replay.records import canonical, digest, parse, seal
from terrain_forecast import preview

from . import drive


class Probe(Inspector):
    """Retain the solver-time pose and strongest pair at the first non-tire strike."""

    def __init__(self, *args):
        super().__init__(*args)
        self.first = None
        self.history = []

    def _record(self, forces, parts, index):
        super()._record(forces, parts, index)
        if self.first is not None:
            return
        d, m = self.data, self.model
        # Use the transforms at which contacts were solved. Integration may
        # already have advanced the stored free joint to the following state.
        base = d.body("base_link")
        self.history.append((*base.xpos[:2], math.atan2(base.xmat[3], base.xmat[0])))
        if forces[index] <= THRESHOLD_N:
            return
        force = np.empty(6)
        for k, (a, b) in enumerate(d.contact.geom):
            if not self._non_tire[a] or not self._non_tire[b]:
                continue
            mj.mj_contactForce(m, d, k, force)
            if force[0] != forces[index]:
                continue
            if m.geom_bodyid[a] == 0:
                a, b = b, a
            if a != parts[index]:
                raise ValueError("first contact component")
            event = dict(
                ms=20 * len(self._peaks) + 2 * index,
                component=m.geom(a).name,
                obstacle=m.geom(b).name,
                point_m=d.contact.pos[k].tolist(),
                normal_n=float(force[0]),
            )
            if m.geom_type[a] == mj.mjtGeom.mjGEOM_CAPSULE:
                # The nominal arm proxy in the stencil is its lower end.
                axis = d.geom_xmat[a].reshape(3, 3)[:, 2]
                endpoints = (
                    d.geom_xpos[a]
                    + np.array([[-1.0], [1.0]]) * m.geom_size[a, 1] * axis
                )
                event["capsule_end_m"] = endpoints[endpoints[:, 2].argmin()].tolist()
                event["radius_m"] = float(m.geom_size[a, 0])
            self.first = event
            return
        raise ValueError("unresolved impact pair")


def to_world(xy, origin):
    c, s = math.cos(origin[2]), math.sin(origin[2])
    return np.asarray(xy) @ np.array([[c, s], [-s, c]]) + origin[:2]


def signed_gap(xy, box, radius):
    """Signed distance from disc edge to an axis-aligned rectangular footprint."""
    delta = np.abs(np.asarray(xy) - [box.x, box.y]) - [box.half_length, box.half_width]
    return (
        np.linalg.norm(delta.clip(min=0), axis=-1)
        + np.minimum(0, delta.max(axis=-1))
        - radius
    )


def densify(poses):
    x = np.arange(len(poses))
    t = np.arange((len(x) - 1) * 10 + 1) / 10
    return np.column_stack(
        [np.interp(t, x, v) for v in (*poses[:, :2].T, np.unwrap(poses[:, 2]))]
    )


def endpoint(path, arm):
    u, v = surface.chassis()[arm]
    c, s = np.cos(path[:, 2]), np.sin(path[:, 2])
    return path[:, :2] + np.column_stack((c * u - s * v, s * u + c * v))


def evidence(x, box):
    row, col = np.indices(preview.SHAPE[1:])
    cells = to_world(
        np.stack(
            (
                preview.X_MIN + (col + 0.5) * preview.RES,
                preview.Y_MIN + (row + 0.5) * preview.RES,
            ),
            axis=-1,
        ),
        x["poses"][0],
    )
    over = signed_gap(cells, box, 0.0) <= 0
    return dict(
        box_cells=int(over.sum()),
        marked=int((over & x["raised"]).sum()),
        measured=int((over & x["support"]).sum()),
    )


def geometry(x, course, event, actual):
    component = event["component"]
    name = event["obstacle"]
    if not name.startswith("patch_") or component not in [
        "arm_" + k for k in surface.WHEEL_BODIES
    ]:
        return dict(category="other")
    arm = surface.WHEEL_BODIES.index(component[4:])
    box = course.ground.patches[int(name[6:])]
    radius = event["radius_m"]
    planned = surface.camera_frame(densify(x["intended"])[None], x["origin"])[0]
    route = to_world(endpoint(planned, arm), x["poses"][0])
    driven = endpoint(actual, arm)
    low = event["capsule_end_m"][:2]
    plan_gap = float(signed_gap(route, box, radius).min())
    real_gap = float(signed_gap(driven, box, radius).min())
    nearest = float(np.linalg.norm(route - low, axis=1).min())
    name = (
        "planned" if plan_gap <= 0 else "executed" if real_gap <= 0 else "outside_proxy"
    )
    return dict(
        category=name,
        planned_m=plan_gap,
        executed_m=real_gap,
        link_at_impact_m=float(signed_gap(low, box, radius)),
        nearest_planned_m=nearest,
        height_m=box.height,
        **evidence(x, box),
    )


def inspect(recipe, row, x):
    course, _ = drive.sim.course(recipe["seed"], recipe["part"], row["index"])
    rig = Probe(course.ground, Motor(**course.motor))
    state = rig.prefix(drive.sim.HISTORY)
    poses = [state.pose]
    for command in x["commands"]:
        poses.append(rig.tick(*map(float, command)).pose)
    path = np.stack(poses)
    path[:, 2] = np.unwrap(path[:, 2])
    impact = rig.contacts()
    s = row["arms"][drive.METHOD]["summary"]
    if (
        not np.array_equal(path, x["poses"])
        or not np.array_equal(impact.peak, x["peak"])
        or impact.summary(rig.model) != s["impact"]
        or rig.first is None
        or rig.first["ms"] != s["impact"]["first_ms"]
    ):
        raise ValueError("different contact replay")
    return dict(
        index=row["index"],
        predicted_m=s["clearance_m"],
        first=rig.first,
        proxy=geometry(x, course, rig.first, np.array(rig.history)),
    )


def run(
    folder,
    root,
    score,
    out,
    *,
    previous=None,
    portable=False,
    pilot=False,
    verify=False,
    progress=None,
):
    raw = score.read_bytes()
    doc = parse(raw)
    if previous is None:
        study = drive
        survey = drive.Survey.open(folder, pilot)
        expected = "survey-drives-1"
    else:
        from stereo_height import drive as study

        survey = study.Survey.open(folder, previous, pilot)
        if survey.prior_key != doc["prior"]:
            raise ValueError("different stereo reference")
        expected = "stereo-height-drives-1"
    if (
        doc["format"] != expected
        or doc["pilot"] is not pilot
        or doc["selection"] != survey.key
    ):
        raise ValueError("different departure study")
    parts = {}
    for part in study.PARTS:
        table = doc["parts"][part]
        parts[part] = {}
        for arm in study.ARMS:
            repo = study.store(root, part, arm, survey, not portable)
            if repo.inventory()[1] != table["sources"][arm]:
                raise ValueError("changed source recording")
            cases = []
            for row, x in repo.read():
                if (x["peak"] > THRESHOLD_N).any():
                    cases.append(
                        inspect(repo.recipe, row, {k: v[0] for k, v in x.items()})
                    )
            if [a["index"] for a in cases] != table["arms"][arm]["contacts"]:
                raise ValueError("strike count or identity")
            counts = dict(Counter(a["proxy"]["category"] for a in cases))
            parts[part][arm] = dict(counts=counts, cases=cases)
            if progress:
                progress(str((part, arm, counts)))
    record = dict(
        format="first-contact-1",
        scope="synthetic",
        pilot=pilot,
        parts=parts,
        score=digest(raw),
        code=digest(Path(__file__).read_bytes()),
    )
    data = canonical(record) + b"\n"
    if verify:
        if out.read_bytes() != data:
            raise ValueError("different contact diagnosis")
    else:
        seal(out, data)
    return digest(data)


def main():
    p = argparse.ArgumentParser(description=__doc__)
    for name in ("folder", "root", "score", "out"):
        p.add_argument(name, type=Path)
    p.add_argument("--previous", type=Path)
    for flag in ("pilot", "portable", "verify"):
        p.add_argument("--" + flag, action="store_true")
    print(run(**vars(p.parse_args()), progress=lambda x: print(x, flush=True)))


if __name__ == "__main__":
    main()
