"""3D replay of the suspension shaft at each verified first impact.

The solver geometry and physical obstacle are privileged diagnostics. No
decision, simulated or physical, sees this information.
"""

from __future__ import annotations
import argparse
from collections import Counter
from pathlib import Path
import numpy as np
from rover_replay.records import canonical, digest, parse, seal
from . import drive, impact


def segment_gap(axes, lower, upper, radius):
    """Return surface gap, closest fraction from end 0 and end-sphere gap.

    A negative gap means intersection. When the centerline itself enters
    the solid box the value saturates at -radius, not penetration depth.
    """
    a = np.asarray(axes, dtype=float)
    lo, hi = np.asarray(lower, dtype=float), np.asarray(upper, dtype=float)
    if (
        a.ndim != 3
        or a.shape[1:] != (2, 3)
        or lo.shape != (3,)
        or hi.shape != (3,)
        or not np.isfinite(a).all()
        or not np.isfinite([lo, hi]).all()
        or np.any(lo > hi)
        or not np.isfinite(radius)
        or radius < 0
    ):
        raise ValueError("capsule or obstacle bounds")
    origin = a[:, 0]
    tangent = a[:, 1] - origin

    def delta(point):
        return point - np.clip(point, lo, hi)

    # Half the derivative of squared distance is monotone nondecreasing.
    # Find its leftmost nonnegative point, including a flat minimum and
    # exact endpoint minima. Fraction uncertainty is under 2 ** -36.
    left, right = np.zeros(len(a)), np.ones(len(a))

    def derivative(t):
        return np.einsum("ij,ij->i", tangent, delta(origin + t[:, None] * tangent))

    start = derivative(left) >= 0
    end = derivative(right) < 0
    for _ in range(36):
        mid = (left + right) * 0.5
        before = derivative(mid) < 0
        left = np.where(before, mid, left)
        right = np.where(before, right, mid)
    fraction = np.where(start, 0, np.where(end, 1, right))
    gap = np.linalg.norm(delta(origin + fraction[:, None] * tangent), axis=1) - radius
    return gap, fraction, np.linalg.norm(delta(origin), axis=1) - radius


def relocate(axis, pose, path):
    """Hold height and tilt fixed while moving a link with body x, y and yaw."""
    axis = np.asarray(axis, dtype=float)
    c, s = np.cos(pose[2]), np.sin(pose[2])
    local = (axis[:, :2] - pose[:2]) @ np.array([[c, -s], [s, c]])
    c, s = np.cos(path[:, 2, None]), np.sin(path[:, 2, None])
    result = np.broadcast_to(axis, (len(path), 2, 3)).copy()
    result[:, :, 0] = path[:, 0, None] + c * local[:, 0] - s * local[:, 1]
    result[:, :, 1] = path[:, 1, None] + s * local[:, 0] + c * local[:, 1]
    return result


def reference(x):
    start = x["poses"][0]
    planned = impact.surface.camera_frame(
        impact.densify(x["intended"])[None], x["origin"]
    )[0]
    return np.column_stack(
        (impact.to_world(planned[:, :2], start), planned[:, 2] + start[2])
    )


class LinkProbe(impact.Probe):
    def watch(self, component):
        self.link = self.model.geom(component).id
        self.static = self.axis()
        self.solver_gap = None

    def axis(self):
        m, d, i = self.model, self.data, self.link
        offset = m.geom_size[i, 1] * d.geom_xmat[i].reshape(3, 3)[:, 2]
        p = d.geom_xpos[i]
        return np.array([p - offset, p + offset])[:: 1 if offset[2] >= 0 else -1]

    def _record(self, forces, parts, index):
        super()._record(forces, parts, index)
        if self.first is not None and self.solver_gap is None:
            self.striking = self.axis()
            obstacle = self.model.geom(self.first["obstacle"]).id
            for contact in self.data.contact:
                if {self.link, obstacle} == set(contact.geom) and np.array_equal(
                    contact.pos, self.first["point_m"]
                ):
                    self.solver_gap = float(contact.dist)
                    return
            raise ValueError("missing recorded solver pair")


def compare(recipe, case, x):
    event = case["first"]
    course, _ = drive.sim.course(recipe["seed"], recipe["part"], case["index"])
    rig = LinkProbe(course.ground, impact.Motor(**course.motor))
    state = rig.prefix(drive.sim.HISTORY)
    rig.watch(event["component"])
    poses = [state.pose]
    for command in x["commands"]:
        poses.append(rig.tick(*map(float, command)).pose)
    path = np.stack(poses)
    path[:, 2] = np.unwrap(path[:, 2])
    actual = np.array(rig.history)
    if (
        rig.first != event
        or not np.array_equal(path, x["poses"])
        or not np.array_equal(rig.contacts().peak, x["peak"])
        or not np.array_equal(rig.striking[0], event["capsule_end_m"])
        or impact.geometry(x, course, event, actual) != case["proxy"]
    ):
        raise ValueError("changed first-contact replay")

    box = course.ground.patches[int(event["obstacle"][6:])]
    bounds = (
        [box.x - box.half_length, box.y - box.half_width, 0.0],
        [box.x + box.half_length, box.y + box.half_width, box.height],
        event["radius_m"],
    )
    gap, t, end = segment_gap(rig.striking[None], *bounds)
    length = np.linalg.norm(rig.striking[1] - rig.striking[0])
    planned = reference(x)
    measures = {}
    for label, axis, pose in (
        ("parked", rig.static, path[0]),
        ("striking", rig.striking, actual[-1]),
    ):
        values = {}
        for name, route in (("planned", planned), ("executed", actual)):
            clearance, _, tip = segment_gap(relocate(axis, pose, route), *bounds)
            values[name + "_m"] = float(clearance.min())
            values[name + "_end_m"] = float(tip.min())
        measures[label] = values
    if measures["striking"]["executed_m"] > gap[0] + 1e-8:
        raise ValueError("missed final pose")
    parked = measures["parked"]
    category = (
        "planned"
        if parked["planned_m"] <= 0
        else "executed"
        if parked["executed_m"] <= 0
        else "neither"
    )
    return dict(
        index=case["index"],
        proxy=case["proxy"]["category"],
        category=category,
        gap_m=float(gap[0]),
        end_m=float(end[0]),
        solver_m=rig.solver_gap,
        along_m=float(t[0] * length),
        length_m=float(length),
        axis_m=rig.striking.tolist(),
        static_m=rig.static.tolist(),
        **measures,
    )


def run(
    folder,
    root,
    score,
    diagnosis,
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
    log = diagnosis.read_bytes()
    diag = parse(log)
    if (
        diag["format"] != "first-contact-1"
        or diag["score"] != digest(raw)
        or diag["code"] != digest(Path(impact.__file__).read_bytes())
        or diag["pilot"] is not pilot
        or doc["pilot"] is not pilot
    ):
        raise ValueError("different impact record")
    if previous is None:
        study = drive
        survey = drive.Survey.open(folder, pilot)
        fmt = "survey-drives-1"
    else:
        from stereo_height import drive as study

        survey = study.Survey.open(folder, previous, pilot)
        if doc["prior"] != survey.prior_key:
            raise ValueError("different prior")
        fmt = "stereo-height-drives-1"
    if doc["format"] != fmt or doc["selection"] != survey.key:
        raise ValueError("different departure study")
    parts = {}
    for part in study.PARTS:
        parts[part] = {}
        for arm in study.ARMS:
            table = doc["parts"][part]
            repo = study.store(root, part, arm, survey, not portable)
            cases = diag["parts"][part][arm]["cases"]
            if (
                repo.inventory()[1] != table["sources"][arm]
                or [c["index"] for c in cases] != table["arms"][arm]["contacts"]
            ):
                raise ValueError("different records")
            rows = []
            other = []
            for case in cases:
                idx = case["index"]
                if case["proxy"]["category"] == "other":
                    other.append(idx)
                    continue
                ((_, trace),) = repo.read(index=idx)
                rows.append(
                    compare(repo.recipe, case, {k: v[0] for k, v in trace.items()})
                )
            counts = dict(Counter(r["category"] for r in rows))
            parts[part][arm] = dict(cases=rows, counts=counts, other=other)
            if progress:
                progress(str((part, arm, counts, other)))
    data = (
        canonical(
            dict(
                format="link-gap-1",
                scope="synthetic",
                pilot=pilot,
                parts=parts,
                diagnosis=digest(log),
                code=digest(Path(__file__).read_bytes()),
            )
        )
        + b"\n"
    )
    if verify:
        if out.read_bytes() != data:
            raise ValueError("different link gaps")
    else:
        seal(out, data)
    return digest(data)


def main():
    p = argparse.ArgumentParser(description=__doc__)
    for name in ("folder", "root", "score", "diagnosis", "out"):
        p.add_argument(name, type=Path)
    p.add_argument("--previous", type=Path)
    for flag in ("pilot", "portable", "verify"):
        p.add_argument("--" + flag, action="store_true")
    print(run(**vars(p.parse_args()), progress=lambda x: print(x, flush=True)))


if __name__ == "__main__":
    main()
