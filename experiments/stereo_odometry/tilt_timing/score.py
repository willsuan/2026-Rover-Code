"""Report vertical errors alongside horizontal, spatial, direction and chord errors."""

from __future__ import annotations

import argparse
import csv
import io
from pathlib import Path

import numpy as np

from rover_replay.records import canonical, digest
from ..centres import recording
from ..direction_faults import score as original
from ..exposure_transfer import capture, faults
from ..trails import timing, record
from . import study


def metrics(entry, gps, travel):
    base = original.observer(entry, gps, travel)
    error = np.asarray(entry["path"]) - gps
    return dict(
        rms_xy_m=base["horizontal_m"]["rms"],
        end_xy_m=base["last"]["horizontal_m"],
        rms_z_m=base["absolute_height_m"]["rms"],
        p95_z_m=base["absolute_height_m"]["p95"],
        end_z_m=base["last"]["up_m"],
        rms_xyz_m=float(np.sqrt(np.mean(np.sum(error**2, axis=1)))),
        end_xyz_m=base["end_3d_m"],
        bearing95_deg=base["bearing_deg"]["p95"],
        median10_mm=1000.0 * base["chord_error_m"]["median"],
        p95_10_mm=1000.0 * base["chord_error_m"]["p95"],
        p95_25_mm=1000.0 * base["error25_m"]["p95"],
        count10=base["count10"],
        success10=base["success10"],
    )


def assess(identity, entry, gps, travel):
    values = metrics(entry, gps, travel)
    counts = entry["counts"]
    secondary = entry.get("secondary", {})
    extra = entry["extra"]
    sensors = identity["received"]
    edits = identity["edits"]
    return dict(
        **values,
        intervals=identity["intervals"],
        travel_m=float(travel[-1]),
        tilt=sensors.get("tilt", 0),
        omitted=edits.get("omitted_tilt", 0),
        after_end=edits.get("after_end_tilt", 0),
        biased=edits.get("changed_tilt", 0),
        unsupported=extra.get("before_history", 0),
        stale=counts.get("expired_tilt", 0) + extra.get("stale_input", 0),
        rejected=counts.get("outlier_tilt", 0),
        used=counts.get("tilt", 0),
        downweighted=counts.get("downweighted_tilt", 0),
        tilt_age_us=entry["ages_us"]["tilt"],
        retimed=extra.get("transported", 0) + extra.get("retimed", 0),
        pending=entry["pending"],
        pitch_steps=extra.get("constant_steps", 0),
        history_steps=extra.get("history_steps", 0),
        drift_steps=extra.get("drift_steps", 0),
        clipped_steps=extra.get("limited_steps", 0),
        secondary_used=secondary.get("tilt"),
        secondary_rejected=secondary.get("outlier_tilt", 0) if secondary else None,
        sun=sensors.get("sun", 0),
        sun_used=counts.get("sun", 0),
        sun_expired=counts.get("expired_sun", 0),
    )


def compare(pairs):
    if set(pairs) != set(faults.VIEWS):
        raise ValueError("all image conditions required")
    rows = tuple(pairs[v] for v in faults.VIEWS)
    checks = {}
    for k in ("rms_z_m", "p95_z_m"):
        old, new = np.array([[r[k] for r in pair] for pair in rows]).T
        checks[k + "_recorded"] = bool(new[0] <= 0.85 * old[0])
        checks[k + "_disturbed"] = bool(np.mean(new[1:]) <= 0.85 * np.mean(old[1:]))
        checks[k + "_tolerance"] = bool(np.all(new <= old + 0.10))
    for k in ("rms_xy_m", "end_xy_m", "rms_xyz_m", "end_xyz_m"):
        checks[k] = all(
            trial[k] <= base[k] + max(0.05, 0.1 * base[k]) for base, trial in rows
        )
    for metric, limit in (
        ("bearing95_deg", 0.1),
        ("p95_10_mm", 2.0),
        ("p95_25_mm", 10.0),
    ):
        checks[metric] = all(
            trial[metric] <= base[metric] + limit for base, trial in rows
        )
    checks["success"] = all(
        100 * (a["success10"] - b["success10"]) <= 2 * a["count10"] for a, b in rows
    )
    checks["coverage"] = all(
        a["count10"] == b["count10"] and a["intervals"] == b["intervals"]
        for a, b in rows
    )
    return dict(passed=all(checks.values()), checks=checks)


def decisions(values, context):
    outcomes = {}
    for n in recording.EVALUATION:
        methods = {}
        for cam in study.CAMERAS:
            for choice in ("original", "drift"):
                candidate = context[choice]["primary"]
                pairs = {
                    v: (
                        values[n, v, cam, "clean", "steady"],
                        values[n, v, cam, "clean", candidate],
                    )
                    for v in faults.VIEWS
                }
                outcome = compare(pairs)
                methods[cam + "_" + candidate] = dict(
                    **outcome,
                    qualified=context[choice]["qualified"],
                    passed_both=context[choice]["qualified"] and outcome["passed"],
                )
        pairs = {
            v: tuple(values[n, v, c, "clean", "steady"] for c in study.CAMERAS)
            for v in faults.VIEWS
        }
        methods["different_camera"] = compare(pairs)
        outcomes[str(n)] = methods
    return outcomes


def score(root, folder, expected, out, *, verify=False):
    timing.preflight()
    manifest = study.inspect(folder, expected)
    values = {}
    report = {}
    table = io.StringIO(newline="")
    writer = None
    references = {}
    for case in study.cases():
        n, view, camera, fault = case
        file = study.path(folder, case).name
        result, _ = study.load(folder, case, manifest["files"][file])
        identity = result["identity"]
        if identity["context"] != manifest["context"]:
            raise ValueError("unknown sensor identity")
        if n not in references:
            rotation, gps = record.route(n).reference(root)
            initial = study.observations.launch(root, record.route(n).first)
            if not np.allclose(initial, rotation, atol=1e-12, rtol=0):
                raise ValueError("different launch")
            travel = np.r_[0.0, np.cumsum(np.linalg.norm(np.diff(gps, axis=0), axis=1))]
            references[n] = digest(canonical(initial.tolist())), gps, travel
        heading, gps, travel = references[n]
        if identity["initial"] != heading or len(gps) - 1 != identity["intervals"]:
            raise ValueError("incomplete motion")
        report[file] = {}
        for method in study.names(fault):
            data = assess(identity, result["results"][method], gps, travel)
            if (
                sum(
                    data[k]
                    for k in ("used", "rejected", "stale", "unsupported", "pending")
                )
                != data["tilt"]
            ):
                raise ValueError("unaccounted tilt input")
            values[(*case, method)] = data
            report[file][method] = data
            row = dict(
                section=n,
                view=view,
                camera=camera,
                scenario=fault,
                method=method,
                **data,
            )
            if writer is None:
                writer = csv.DictWriter(
                    table, fieldnames=list(row), lineterminator="\n"
                )
                writer.writeheader()
            writer.writerow(
                {k: round(v, 8) if type(v) is float else v for k, v in row.items()}
            )
    decision = decisions(values, manifest["context"])
    key = capture.write(
        folder / "results.json",
        dict(
            format="tilt-scores-1",
            forecasts=expected,
            code=digest(Path(__file__).read_bytes()),
            decision=decision,
            results=report,
        ),
        verify,
    )
    print(record.write(out, table.getvalue().encode(), verify))
    return key


def main():
    p = argparse.ArgumentParser(description=__doc__)
    for name in ("root", "folder", "out"):
        p.add_argument(name, type=Path)
    p.add_argument("--expected", required=True)
    p.add_argument("--verify", action="store_true")
    print(score(**vars(p.parse_args())))


if __name__ == "__main__":
    main()
