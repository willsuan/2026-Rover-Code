"""Describe the two frozen predictors after scoring. No training or selection."""

from __future__ import annotations

import argparse
from pathlib import Path

import numpy as np

from corridor_study import paths, surface
from rover_dynamics.scores import wrapped
from rover_replay.records import canonical, digest, parse, seal

from . import drive, model, planner, train


def edge_errors(regions, labels, fitted, guarded):
    """Hold the one-to-one matching fixed across three stages of the estimate."""
    rows = []
    indexed = [(region, i) for i, region in enumerate(regions)]
    for i, target_delta in train.paired_blocks(indexed, labels):
        target = regions[i] + target_delta
        rows.append(np.stack([regions[i], fitted[i], guarded[i]]) - target)
    return rows


def motion_errors(nominal, predicted, actual):
    """Error at the first physical crossing of each positive forward station.

    Give each drive one observation. Include stops, strikes and severe errors
    but never extrapolate into a portion of the route the rover did not reach.
    """
    if actual[0, 0] != 0.0:
        raise ValueError("expected a trajectory in the parked frame")
    x = nominal[:, 0]
    eligible = x > 0
    reached = eligible & (x <= actual[:, 0].max())
    counts = (int(eligible.sum()), int(reached.sum()))
    if not reached.any():
        return counts, None
    k = np.searchsorted(np.maximum.accumulate(actual[:, 0]), x[reached])
    a, b = actual[k - 1], actual[k]
    fraction = (x[reached] - a[:, 0]) / (b[:, 0] - a[:, 0])
    reference = a + fraction[:, None] * (b - a)
    delta = np.stack([nominal[reached, 1:], predicted[reached, 1:]]) - reference[:, 1:]
    delta[:, :, 1] = wrapped(delta[:, :, 1])
    return counts, np.abs(delta).mean(axis=1)


def summarize_edges(rows):
    if not rows:
        return None
    values = np.stack(rows)
    # Positive inward error puts an estimated face inside the actual block.
    inward = np.maximum(0.0, values * [1, 1, -1, -1, -1])
    return {
        name: dict(
            mean_absolute_m=np.abs(values[:, i]).mean(axis=0).tolist(),
            p95_inward_m=np.percentile(inward[:, i], 95, axis=0).tolist(),
        )
        for i, name in enumerate(("raw", "fitted", "guarded"))
    }


def summarize_motion(rows):
    if not rows:
        return None
    values = np.stack(rows)
    return dict(
        mean_absolute=values.mean(axis=0).tolist(),
        p95_absolute=np.percentile(values, 95, axis=0).tolist(),
        improved=(values[:, 1] < values[:, 0]).sum(axis=0).tolist(),
        worse=(values[:, 1] > values[:, 0]).sum(axis=0).tolist(),
    )


def run(setup, root, report):
    scores = parse(report)
    if scores["format"] != "swept-results-1" or scores["residuals"] != setup.key:
        raise ValueError("expected matching swept result")
    network = setup.suite.survey.models["agreement"]
    edges, motion = [], []
    truth = detected = departures = forecasts = struck = 0
    eligible = reached = requests = 0
    for name in drive.SMOKE if scores["smoke"] else drive.PRIMARY:
        repo = drive.store(root, name, setup)
        if repo.inventory()[1] != scores["sources"][name]:
            raise ValueError("different score input")
        spec = repo.recipe
        j = spec["arms"].index("candidate")
        for package, arrays in repo.read():
            row = package["cases"]["candidate"]
            raw = {k: v[j] for k, v in arrays.items()}
            route = paths.Route(**row["reference"])
            frame = drive.previous.stereo.measure.read(raw["pair"])
            output = network.predict(frame)
            view = planner.select(
                route, raw["origin"], frame.patch.preview, output, setup.residuals
            )
            if row["sweep"] != drive.describe(view):
                raise ValueError("different predicted geometry or motion")
            # The decision is complete before looking up any ground truth.
            c, _ = drive.previous.S.course(spec["seed"], spec["part"], row["index"])
            labels = [train.reference_box(p, raw["poses"][0]) for p in c.ground.patches]
            regions = [box for box, _ in model.components(output.risk, output.height)]
            fitted = setup.residuals.boxes(output.risk, output.height)
            edges.extend(edge_errors(regions, labels, fitted, view.boxes))
            requests += 1
            truth += len(labels)
            detected += len(regions)
            departures += int(not view.proposal.held)
            if view.forecast is None:
                continue
            forecasts += 1
            knots = np.array([view.proposal.knots])
            plan = paths.geometry(route, knots).path
            nominal = surface.camera_frame(plan, raw["origin"])[0]
            physical = surface.camera_frame(raw["poses"][None], raw["poses"][0])[0]
            (possible, covered), err = motion_errors(nominal, view.forecast, physical)
            eligible += possible
            reached += covered
            if err is not None:
                motion.append(err)
                struck += int((raw["peak"] > 1.0).any())
    if not scores["smoke"]:
        expected = scores["primary"]["arms"]["candidate"]
        if requests != expected["requests"] or departures != expected["departures"]:
            raise ValueError("unmatched controls")
    return dict(
        format="swept-prediction-check-1",
        scope="synthetic",
        smoke=scores["smoke"],
        source=digest(report),
        script=digest(Path(__file__).read_bytes()),
        requests=requests,
        departures=departures,
        terrain=dict(
            truth=truth,
            detected=detected,
            matched=len(edges),
            missed=truth - len(edges),
            unmatched=detected - len(edges),
            order=["near_x", "lower_y", "far_x", "upper_y", "height"],
            errors=summarize_edges(edges),
        ),
        tracking=dict(
            forecasts=forecasts,
            measured=len(motion),
            strikes=struck,
            eligible=eligible,
            reached=reached,
            order=["lateral_m", "heading_rad"],
            estimates=["nominal", "fitted"],
            errors=summarize_motion(motion),
        ),
    )


def main():
    p = argparse.ArgumentParser(description=__doc__)
    drive.arguments(p)
    p.add_argument("scores", type=Path)
    p.add_argument("report", type=Path)
    p.add_argument("--verify", action="store_true")
    args = p.parse_args()
    data = (
        canonical(run(drive.Setup.open(args), args.out, args.scores.read_bytes()))
        + b"\n"
    )
    if args.verify:
        if data != args.report.read_bytes():
            raise ValueError("different predictor diagnostics")
    else:
        seal(args.report, data)
    print(digest(data))


if __name__ == "__main__":
    main()
