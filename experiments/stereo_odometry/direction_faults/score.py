"""Evaluate the complete sealed set of camera and direction combinations."""

from __future__ import annotations

import argparse
import csv
import io
from pathlib import Path

import numpy as np

from rover_replay.records import canonical, digest
from .. import audit
from ..centres import recording
from ..exposure_transfer import capture, faults
from ..sky import observations, study as original
from ..trails import record, measure, timing
from . import arrivals, study


def observer(entry, gps, travel):
    xyz = np.asarray(entry["path"], float)
    result = original.score(xyz, gps, travel)
    track = measure.Chain(xyz, np.zeros(len(xyz), int))
    d10, a = measure.lengths(gps, dict(camera=track), 10)
    d25, b = measure.lengths(gps, dict(camera=track), 25)
    return dict(
        **result,
        end_3d_m=float(np.linalg.norm(xyz[-1] - gps[-1])),
        success10=int((abs(a["camera"] - d10) <= 0.1).sum()),
        count10=len(d10),
        count25=len(d25),
        error25_m=audit.stats(abs(b["camera"] - d25)),
        counts=entry["counts"],
        ages=entry["ages_us"],
        updates=entry["updates"],
    )


def camera_change(previous, current):
    checks = dict(
        rms=current["horizontal_m"]["rms"] < previous["horizontal_m"]["rms"],
        endpoint=current["last"]["horizontal_m"] < previous["last"]["horizontal_m"],
        bearing=current["bearing_deg"]["p95"] <= 1.1 * previous["bearing_deg"]["p95"],
        chord10=current["chord_error_m"]["p95"]
        <= previous["chord_error_m"]["p95"] + 0.002,
        chord25=current["error25_m"]["p95"] <= previous["error25_m"]["p95"] + 0.010,
    )
    return dict(passed=all(checks.values()), criteria=checks)


def comparison(trials):
    if set(trials) != set(study.cases()):
        raise ValueError("incomplete measurements")
    controls = {}
    for n in recording.EVALUATION:
        for view in faults.VIEWS:
            methods = {
                k: trials[n, view, k, "clean"]["methods"]["steady"]
                for k in study.CAMERAS
            }
            controls[f"{n}-{view}"] = {
                a + "_to_" + b: camera_change(methods[a], methods[b])
                for a, b in (
                    ("factory", "scalar"),
                    ("factory", "response"),
                    ("scalar", "response"),
                    ("factory", "learned"),
                    ("scalar", "learned"),
                )
            }
    gains = {}
    for mode in study.CAMERAS:
        counts = {}
        for fault in arrivals.SCENARIOS:
            checks = [
                value["checks"]
                for (_, _, k, f), value in trials.items()
                if (k, f) == (mode, fault)
            ]
            counts[fault] = dict(
                trials=len(checks),
                beats_vision=sum(c["vision_rms"] and c["vision_last"] for c in checks)
                if fault != "no_vectors"
                else None,
                original_gate=sum(all(c.values()) for c in checks)
                if fault == "clean"
                else None,
            )
        gains[mode] = counts
    return dict(clean_controls=controls, steadier=gains)


def evaluate(root, folder, expected):
    manifest = study.inspect(folder, expected)
    # No position reader is called until all files, cases and camera forecasts match.
    reports = {}
    for n in recording.EVALUATION:
        rotation, gps = record.route(n).reference(root)
        travel = np.r_[0.0, np.linalg.norm(np.diff(gps, axis=0), axis=1).cumsum()]
        initial = observations.launch(root, record.route(n).first)
        if not np.allclose(initial, rotation, atol=1e-12, rtol=0):
            raise ValueError("different launch orientation")
        for case in study.cases():
            if case[0] != n:
                continue
            row = study.load(folder, manifest, case)
            identity = row["identity"]
            payload = row["result"]
            if identity["interval_count"] != len(gps) - 1 or identity[
                "initial"
            ] != digest(canonical(initial.tolist())):
                raise ValueError("incomplete or mismatched launch")
            methods = {
                k: observer(v, gps, travel) for k, v in payload["estimates"].items()
            }
            report = dict(
                methods=methods,
                intervals=len(gps) - 1,
                stopped=None,
                travel_m=float(travel[-1]),
                events=payload["events"],
                received=payload["received"],
                edits=payload["edits"],
                round_trip_peak_m=payload["round_trip_peak_m"],
            )
            report["checks"] = original.decision(report, "steady")
            reports[case] = report
    return reports


def summarize(case, report, name):
    section, view, camera, scenario = case
    value = report["methods"][name]
    edits = report["edits"]
    counts = value["counts"]
    readings = report["received"]
    horizontal = value["horizontal_m"]
    row = dict(
        section=section,
        view=view,
        camera=camera,
        scenario=scenario,
        reader=name,
        intervals=report["intervals"],
        rms_m=horizontal["rms"],
        peak_m=horizontal["max"],
        end_m=value["last"]["horizontal_m"],
        end_3d_m=value["end_3d_m"],
        vertical95_m=value["absolute_height_m"]["p95"],
        bearing95_deg=value["bearing_deg"]["p95"],
        count10=value["count10"],
        success10=value["success10"],
        median10_mm=1000 * value["chord_error_m"]["median"],
        p95_10_mm=1000 * value["chord_error_m"]["p95"],
        p95_25_mm=1000 * value["error25_m"]["p95"],
    )
    for source in ("sun", "tilt"):
        row.update(
            {
                f"{source}_available": readings.get(source, 0),
                f"{source}_omitted": edits.get("omitted_" + source, 0),
                f"{source}_after_end": edits.get("after_end_" + source, 0),
                f"{source}_updates": counts.get(source, 0),
                f"{source}_expired": counts.get("expired_" + source, 0),
                f"{source}_downweighted": counts.get("downweighted_" + source, 0),
                f"{source}_rejected": counts.get("outlier_" + source, 0),
            }
        )
    row["old_both"] = counts.get("too_old", 0)
    row["no_anchor"] = counts.get("no_initial_sun", 0)
    row["missing_vectors_peak_um"] = (
        report["round_trip_peak_m"] * 1e6
        if report["round_trip_peak_m"] is not None and name != "vision"
        else ""
    )
    return {k: round(v, 8) if isinstance(v, float) else v for k, v in row.items()}


def table(reports):
    data = io.StringIO(newline="")
    writer = None
    for case in study.cases():
        for name in arrivals.READERS:
            row = summarize(case, reports[case], name)
            if writer is None:
                writer = csv.DictWriter(data, fieldnames=list(row), lineterminator="\n")
                writer.writeheader()
            writer.writerow(row)
    return data.getvalue().encode()


def run(root, folder, expected, *, out=None, verify=False):
    timing.preflight()
    results = evaluate(root, folder, expected)
    payload = dict(
        format="paired-directions-1",
        source=expected,
        scoring=digest(Path(__file__).read_bytes()),
        results={study.filename(*case): row for case, row in results.items()},
        decision=comparison(results),
    )
    key = capture.write(folder / "results.json", payload, verify)
    if out is not None:
        print(record.write(out, table(results), verify))
    return key


def main():
    p = argparse.ArgumentParser(description=__doc__)
    for name in ("root", "folder"):
        p.add_argument(name, type=Path)
    p.add_argument("--expected", required=True, help="SHA-256 of the forecast manifest")
    p.add_argument("--out", type=Path)
    p.add_argument("--verify", action="store_true")
    print(run(**vars(p.parse_args())))


if __name__ == "__main__":
    main()
