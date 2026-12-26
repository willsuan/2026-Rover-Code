"""Build an offline comparison from sealed estimates. Export only error series."""

from __future__ import annotations

import argparse
from pathlib import Path
import numpy as np

from rover_replay.records import canonical, digest, parse
from ..trails import record
from . import methods, study

CHOICE = "c8c439270201cbaa45afbefe2df64b95f627b65fe202febc5d52fc74d30c04c1"
RESULT = "af2d8e018238a5ffb487fe7f4796a423242117f13db493116c6fcfa2bc4bf61f"
TRACKS = ("vision", "tilt", "anchored", "steady")


def millimeters(v):
    x = np.asarray(v, float)
    if (
        x.ndim != 1
        or not len(x)
        or not np.isfinite(x).all()
        or (x < 0).any()
        or (x > 10000).any()
    ):
        raise ValueError("error or distance outside display range")
    return np.rint(x * 1000).astype(int).tolist()


def summary(values):
    return dict(
        last=float(values[-1]),
        peak=float(max(values)),
        rms=float(np.sqrt(np.mean(values**2))),
        mm=millimeters(values),
    )


def errors(points, truth, report):
    values = np.asarray(points, float)
    if not (
        len(truth) >= 2
        and values.shape == truth.shape == (len(truth), 3)
        and np.all(values[0] == 0)
        and np.all(truth[0] == 0)
    ):
        raise ValueError("different launch or incomplete positions")
    diff = values - truth
    directions = (np.linalg.norm(diff[:, :2], axis=1), abs(diff[:, 2]))
    out = {}
    for name, direction, measured in zip(
        ("H", "V"), directions, ("horizontal_m", "absolute_height_m"), strict=True
    ):
        item = summary(direction)
        if report[measured]["n"] != len(values) or not np.allclose(
            [item["rms"], item["peak"]],
            [report[measured]["rms"], report[measured]["max"]],
            rtol=0,
            atol=1e-12,
        ):
            raise ValueError("published errors disagree with track")
        out[name] = item
    return out


def load(path, key):
    raw = path.read_bytes()
    if digest(raw) != key:
        raise ValueError("modified result")
    data = parse(raw)
    if not isinstance(data, dict) or canonical(data) != raw:
        raise ValueError("malformed result")
    return data


def build(raw, source):
    doc = load(source / "comparison.json", RESULT)
    if (
        doc["selection"] != CHOICE
        or doc["choice"] != "steady"
        or study.selected(source, CHOICE) != "steady"
        or doc["approval"] is not False
    ):
        raise ValueError("unrecognized direction comparison")
    routes = study.held(Path(__file__).with_name("archives.json"))
    output = {}
    for n, route in routes.items():
        _, survey = route.reference(raw)
        times = np.array(route.times(raw), dtype=np.int64)
        size = 1 + int(np.flatnonzero(np.diff(times) > record.capture.GAP)[0])
        truth = survey[:size]
        travel = np.r_[0.0, np.cumsum(np.linalg.norm(np.diff(truth, axis=0), axis=1))]
        readings = {}
        for reader in study.METHODS:
            panel = {}
            for case in methods.FAULTS:
                key = f"{n:02}-{reader}-{case}"
                report = doc["reports"][key]
                run = load(source / "held" / (key + ".json"), report["trace"])
                if (
                    run["intervals"] + 1 != size
                    or run["stopped"] != "capture_gap"
                    or run["perturbation"] != case
                    or run["section"] != n
                    or run["reader"] != reader
                ):
                    raise ValueError("unmatched route or gap")
                table = {
                    name: errors(
                        run["forecasts"][name]["path"], truth, report["methods"][name]
                    )
                    for name in TRACKS
                }
                used = report["methods"]["steady"]["counts"]
                table["used"] = [used.get(k, 0) for k in ("sun", "tilt", "outlier_sun")]
                edits = report["edits"]
                table["changes"] = sum(
                    edits.get(k, 0)
                    for k in (
                        "measured_vertical",
                        "nominal_vertical",
                        "omitted_sun",
                        "omitted_tilt",
                    )
                )
                panel[case] = table
            readings[reader] = panel
        output[f"{n:02}"] = dict(
            distance=millimeters(travel),
            elapsed_ms=np.rint((times[:size] - times[0]) / 1000).astype(int).tolist(),
            total=len(times) - 1,
            readings=readings,
        )
    return output


def html(data):
    encoded = canonical(data).decode("utf-8").replace("<", "\\u003c")
    template = Path(__file__).with_name("profile.html").read_text(encoding="utf-8")
    if template.count("@@PROFILE@@") != 1:
        raise ValueError("missing data slot")
    return template.replace("@@PROFILE@@", encoded).encode("utf-8")


def main():
    p = argparse.ArgumentParser(description=__doc__)
    for name in ("raw", "study", "output"):
        p.add_argument(name, type=Path)
    p.add_argument("--verify", action="store_true")
    args = p.parse_args()
    print(record.write(args.output, html(build(args.raw, args.study)), args.verify))


if __name__ == "__main__":
    main()
