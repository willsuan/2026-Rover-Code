"""Export causal warning views and a separate truth-only drift diagnostic."""

from __future__ import annotations

import argparse
from pathlib import Path

import numpy as np
from corridor_study import surface
from rover_dynamics.scores import wrapped
from rover_replay.records import canonical, digest, parse, seal
from stop_replay.recorder import Recorder

from . import drive, geometry, replay, warning, warning_score


def decision(monitor, reading):
    sampled = None
    if monitor.available:
        # Re-evaluate each individual sample solely to locate the forecast's
        # first overlap for the animation. This never controls an alarm.
        gaps = geometry.clearance(reading.forecast[:, None], monitor.boxes)[:, :, 0]
        sampled = gaps.min(axis=1)
        if not np.isclose(sampled.min(), reading.gaps_m["twist"], rtol=0, atol=1e-8):
            raise ValueError("different sampled suspension clearance")
        sampled = sampled.tolist()
    return dict(
        ms=reading.ms,
        pose=reading.pose.tolist(),
        prior=reading.prior.tolist(),
        velocity=reading.velocity.tolist(),
        drift_m=reading.drift_m,
        forecast=reading.forecast.tolist(),
        forecast_gaps_m=sampled,
        gaps_m=reading.gaps_m,
        flags=reading.flags,
    )


class Probe(Recorder):
    def simulate(self, commands):
        self.path = []
        return super().simulate(commands)

    def contacts(self, samples, i, j):
        super().contacts(samples, i, j)
        # mj_step may have advanced the free joint. Use the base transform
        # at the solve, exactly as for the first-force contact measurement.
        base = self.data.body("base_link")
        self.path.append((*base.xpos[:2], np.arctan2(base.xmat[3], base.xmat[0])))


def deviation(ms, actual, reference):
    """Separate lateral path error from being behind schedule along the route."""
    same_x = [np.interp(actual[0], reference[:, 0], v) for v in reference[:, 1:].T]
    ticks = warning.STEP_MS * np.arange(len(reference))
    timed = np.array([np.interp(ms, ticks, v) for v in reference.T])
    return dict(
        ms=int(ms),
        pose=actual.tolist(),
        on_path_span=bool(reference[0, 0] <= actual[0] <= reference[-1, 0]),
        same_x_dy_m=float(actual[1] - same_x[0]),
        same_x_dyaw_rad=float(wrapped(actual[2] - same_x[1])),
        timed_dx_m=float(actual[0] - timed[0]),
        timed_dy_m=float(actual[1] - timed[1]),
    )


def truth(course, raw, key, path, hit, calls):
    """Use solver positions only after all alerts and forecasts are finalized."""
    rig = Probe(course.ground, replay.viewer.Motor(**course.motor))
    log = rig.simulate(raw["commands"])
    if (
        log.key != key
        or not np.array_equal(log.trace.pose, raw["poses"])
        or not np.array_equal(log.contact.peak, raw["peak"])
    ):
        raise ValueError("different physical replay")
    times = log.contact.times.ravel()
    struck = np.flatnonzero(log.contact.peak.ravel() > 1.0)
    if hit != (int(times[struck[0]]) if len(struck) else None):
        raise ValueError("different force event")
    if not calls:
        return []
    local = surface.camera_frame(np.asarray(rig.path)[None], raw["poses"][0])[0]
    indices = {int(t): i for i, t in enumerate(times)}
    stamps = set(range(0, warning.INTERVAL_MS * calls, warning.INTERVAL_MS))
    if hit is not None:
        # Boundary times may appear twice. Preserve the exact first solve
        # with force above the threshold, including at a tick endpoint.
        indices[hit] = int(struck[0])
        stamps = {ms for ms in stamps if ms < hit}
        stamps.update(range(hit, max(-1, hit - 1001), -200))
    return [deviation(ms, local[indices[ms]], path) for ms in sorted(stamps)]


def build(setup, root, source):
    doc = parse(source)
    if (
        doc["format"] != "swept-clearance-view-1"
        or doc["residuals"] != setup.key
        or doc["scope"] != "synthetic"
        or doc["stepMs"] != 2
        or doc["sampleMs"] != 20
        or doc["thresholdN"] != 1
    ):
        raise ValueError("expected synthetic drive replay")
    cases = []
    for clip in doc["courses"]:
        name = clip["block"]
        label = f"{name}/{clip['index']}"
        recipe, row, arrays, key = replay.fetch(setup, root, label)
        boxes = row["cases"]["candidate"]["sweep"]["boxes"]
        if (
            key != doc["sources"].get(name)
            or clip["seed"] != recipe["seed"]
            or clip["part"] != recipe["part"]
            or clip["survey"]["boxes"] != boxes
            or [r["id"] for r in clip["runs"]] != list(warning_score.OPTIONS)
        ):
            raise ValueError("different drive input")
        course, _ = drive.previous.S.course(
            recipe["seed"], recipe["part"], clip["index"]
        )
        runs = []
        for record in clip["runs"]:
            arm = record["id"]
            j = recipe["arms"].index(arm)
            raw = {k: v[j] for k, v in arrays.items()}
            entry = row["cases"][arm]["arms"][drive.previous.METHOD]
            if (
                record["verdict"] != entry
                or not np.array_equal(clip["survey"]["start"], raw["poses"][0])
                or not np.array_equal(clip["survey"]["origin"], raw["origin"])
            ):
                raise ValueError("different drive or frame")
            calls = entry["summary"]["original"]["decisions"]
            sensors = {
                k: raw[k]
                for k in ("intended", "origin", "applied", "feedback", "motion")
            }
            monitor, stream = warning_score.observations(sensors, boxes, calls)
            readings = list(stream)
            controls = warning.first_alerts(readings)
            decisions = [decision(monitor, r) for r in readings]
            hit = entry["summary"]["impact"]["first_ms"]
            first = controls["twist"]
            runs.append(
                dict(
                    id=arm,
                    key=record["key"],
                    decisions=decisions,
                    controls=controls,
                    warning_ms=first,
                    hit_ms=hit,
                    lead_ms=None if first is None or hit is None else hit - first,
                    truth=truth(course, raw, record["key"], monitor.path, hit, calls),
                )
            )
        cases.append(dict(id=label, runs=runs))
    return dict(
        format="swept-warning-view-1",
        scope="synthetic",
        source=digest(source),
        detector=digest(Path(warning.__file__).read_bytes()),
        frame="parked",
        observation_ms=100,
        decision_ms=warning.INTERVAL_MS,
        forecast_offsets_ms=warning.OFFSETS.tolist(),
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
            raise ValueError("different warning replay")
    else:
        seal(args.report, data)
    print(digest(data))


if __name__ == "__main__":
    main()
