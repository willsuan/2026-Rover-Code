"""Export verified paired synthetic trajectories in the drive review format."""

from __future__ import annotations

import argparse
import base64
from pathlib import Path

import cv2
import numpy as np

from corridor_study import paths, surface
from drive_review import export as viewer
from rover_replay.records import canonical, digest, seal
from terrain_forecast.preview import RES, X_MIN, Y_MIN

from . import capture, drive, geometry, planner, score


def png(gray):
    ok, pixels = cv2.imencode(".png", gray)
    if not ok:
        raise ValueError("camera PNG")
    return base64.b64encode(pixels.tobytes()).decode("ascii")


def run(course, name, entry, raw):
    rig = viewer.Recorder(course.ground, viewer.Motor(**course.motor))
    log = rig.simulate(raw["commands"])
    if (
        not np.array_equal(log.trace.pose, raw["poses"])
        or not np.array_equal(log.contact.peak, raw["peak"])
        or not np.array_equal(log.trace.twist[-10:], raw["end_twist"])
    ):
        raise ValueError("different contact, pose or terminal motion in solver replay")
    record = viewer.package(rig.model, log, log.key, name, raw["intended"][::5, :2])
    summary = entry["summary"]
    if any(
        record["contact"][k] != summary["impact"][k]
        for k in ("first_ms", "observed_ms", "peak_n")
    ):
        raise ValueError("contact verdict changed")
    hold = summary["first_hold"]
    record["hold"] = None if hold is None else hold * viewer.PERIOD_MS
    record["verdict"] = entry
    return record, viewer.fixture(rig.model)


def alternatives(route, origin, view, weights):
    """Return a deterministic sample of actual search paths, before fine checks."""
    plan = view.proposal
    if plan.candidates <= 1:
        return dict(total=plan.candidates, searched=False, curves=[])
    controls, costs, margins = planner.search(route, origin, view.boxes, weights)
    if len(controls) != plan.candidates:
        raise ValueError("different route pool")
    # Keep the original requested path, the selected offset and a range of
    # costs. Ranks here describe heuristic proposals, not final feasibility.
    ids = [0]
    if plan.knots is not None:
        (winner,) = np.flatnonzero(np.all(controls == plan.knots, axis=1))
        ids.append(int(winner))
    order = np.argsort(costs, kind="stable")
    sample = np.linspace(0, len(order) - 1, min(46, len(order)), dtype=int)
    keep = np.unique(np.r_[ids, order[sample]])
    local = surface.camera_frame(paths.geometry(route, controls[keep]).path, origin)
    return dict(
        total=len(controls),
        searched=True,
        curves=[
            dict(
                id=int(index),
                knots=controls[index].tolist(),
                chosen=tuple(controls[index]) == plan.knots,
                coarseCost=float(costs[index]),
                coarseGap=float(margins[index]),
                poses=line[::2].round(6).tolist(),
            )
            for index, line in zip(keep, local)
        ],
    )


def course(setup, recipe, package, arrays):
    s = drive.previous.S
    i = package["index"]
    c, opt = s.course(recipe["seed"], recipe["part"], i)
    origin, pair = drive.previous.stereo.parked(c, opt)
    names = ("selected", "candidate")
    plans = drive.survey(c.route, origin, pair, setup, names)
    runs = []
    fixture = None
    for name in names:
        j = recipe["arms"].index(name)
        raw = {k: v[j] for k, v in arrays.items()}
        row = package["cases"][name]
        score.check_route(*plans[name], row, raw)
        score.replay(recipe, name, setup, c.route, row, raw)
        entry = row["arms"][drive.previous.METHOD]
        record, rig = run(c, name, entry, raw)
        if record["impacts"]:
            record["probe"] = score.inspect_contact(recipe, row, raw)
        if fixture is not None and rig != fixture:
            raise ValueError("different physical fixture")
        fixture = rig
        runs.append(record)

    view = plans["candidate"][2]
    doc = drive.describe(view)
    prediction = setup.suite.survey.models["agreement"].image(pair)
    requested = c.route.sample(np.arange(s.route.LENGTH + 1))[0]
    return dict(
        part=recipe["part"],
        block=recipe["block"],
        index=i,
        seed=recipe["seed"],
        post=None,
        fixture=fixture,
        runs=runs,
        request=requested.round(6).tolist(),
        survey=dict(
            frame="parked",
            start=arrays["poses"][0, 0].tolist(),
            origin=origin.tolist(),
            pair=[png(x) for x in pair],
            support=png(255 * arrays["support"][0].astype("u1")),
            raised=png(255 * plans["selected"][1]["raised"].astype("u1")),
            risk=png(np.rint(255 * prediction.risk).astype("u1")),
            lower=[X_MIN, Y_MIN],
            cell=RES,
            pool=alternatives(c.route, origin, view, setup.residuals),
            boxes=doc["boxes"],
            endGaps=doc["endpoint"],
            margins=doc["margins"],
            sampling=doc["sampling"],
            required=planner.CFG.reserve,
            forecast=None if view.forecast is None else view.forecast.round(6).tolist(),
        ),
    )


def fetch(setup, root, label):
    block = label.split("/")[0]
    part, seed, index = capture.resolve(label)
    if block in capture.DEVELOPMENT:
        # Development clips are regenerated, never counted as fresh roads.
        recipe = dict(
            block=block,
            part=part,
            lag=0,
            seed=seed,
            arms=["selected", "candidate"],
        )
        row, arrays = drive.produce(recipe, setup, index, reuse=False)
        return recipe, row, arrays, None
    repo = drive.store(root, block, setup)
    ((row, arrays),) = repo.read(index=index)
    return repo.recipe, row, arrays, repo.inventory()[1]


def build(setup, root, examples):
    courses, sources = [], {}
    for label in examples:
        recipe, row, arrays, source = fetch(setup, root, label)
        if source is not None:
            sources[recipe["block"]] = source
        courses.append(course(setup, recipe, row, arrays))
    shafts, hubs, radius, length, width = geometry.body()
    return dict(
        format="swept-clearance-view-1",
        scope="synthetic",
        solver=viewer.mj.mj_versionString(),
        sampleMs=viewer.PERIOD_MS,
        stepMs=2,
        thresholdN=viewer.THRESHOLD_N,
        wheels=viewer.WHEEL_BODIES,
        nominal=dict(
            shafts=shafts.tolist(),
            hubs=hubs.tolist(),
            radius=radius,
            halfLength=length,
            halfWidth=width,
        ),
        courses=courses,
        sources=sources,
        residuals=setup.key,
    )


def main():
    p = argparse.ArgumentParser(description=__doc__)
    drive.arguments(p)
    p.add_argument("file", type=Path)
    p.add_argument("examples", nargs="+")
    p.add_argument("--verify", action="store_true")
    a = p.parse_args()
    doc = build(drive.Setup.open(a), a.out, a.examples)
    data = canonical(doc) + b"\n"
    if a.verify:
        if a.file.read_bytes() != data:
            raise ValueError("different replay")
    else:
        seal(a.file, data)
    print(len(data), digest(data))


if __name__ == "__main__":
    main()
