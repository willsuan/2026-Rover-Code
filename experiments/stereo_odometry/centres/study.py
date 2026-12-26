"""Seal the camera-only split, then score in a separate pass."""

from __future__ import annotations

from collections import defaultdict
from pathlib import Path
import argparse

import numpy as np

from rover_replay.records import canonical, digest, parse
from .. import audit
from ..exposure_transfer import capture, faults
from ..trails import drift, measure, record, timing
from ..window.capture import GAP
from . import camera, metrics, recording

MAIN = ("stock", "rays", "patch", "precise", "opposite")
PRIMARY = "rays"


def cases(split):
    if split not in ("dev", "eval"):
        raise ValueError("unknown split")
    sections = recording.DEVELOPMENT if split == "dev" else recording.EVALUATION
    for n in sections:
        for view in ("original",) if n in faults.CHECK else faults.VIEWS:
            group = tuple(camera.TRIALS) if (n, view) == (22, "original") else MAIN
            yield n, view, group


def validate(rows):
    if not rows or rows[0]["accepted"] or rows[0]["reason"] != "initial":
        raise ValueError("missing first exposure")
    for a, b in zip(rows, rows[1:]):
        dt = b["stamp_us"] - a["stamp_us"]
        if (
            dt <= 0
            or b["frame"] != a["frame"] + 1
            or (dt > GAP) != (b["reason"] == "capture_gap")
            or (dt > GAP and b["accepted"])
            or b["accepted"] is not (b["transform"] is not None)
            or b["recovery"] not in (0, 1)
            or b["replaced"] not in (0, 1)
            or b["replaced"] > b["recovery"]
        ):
            raise ValueError("invalid transition")
        if b["accepted"]:
            transform = np.array(b["transform"])
            if (
                transform.shape != (4, 4)
                or not np.isfinite(transform).all()
                or not np.allclose(transform[3], [0, 0, 0, 1], rtol=0, atol=1e-8)
                or abs(np.linalg.det(transform[:3, :3]) - 1) > 1e-7
                or not np.allclose(
                    transform[:3, :3].T @ transform[:3, :3],
                    np.eye(3),
                    rtol=0,
                    atol=1e-7,
                )
            ):
                raise ValueError("invalid transformation")


def gather(
    root, prior, folder, split, *, acquire=False, verify=False, development=None
):
    if (split == "eval") != (development is not None):
        raise ValueError("evaluation requires a development digest")
    if development is not None:
        calibration(folder, development)
    reports = {}
    receipts = {}
    for section, view, names in cases(split):
        source, key = recording.reference(root, prior, section, view)
        data = {}
        for name in names:
            file = recording.path(folder, section, view, name)
            convention = camera.TRIALS[name]
            if acquire:
                print(file.name, flush=True)
                evidence, sha = recording.generate(
                    root,
                    folder,
                    section,
                    view,
                    name,
                    convention,
                    source,
                    key,
                    verify=verify,
                )
            else:
                evidence, sha = recording.load(file, key, convention, source)
            validate(evidence["observations"])
            receipts[file.name] = sha
            data[name] = evidence["observations"]
        reports[section, view] = data
    manifest = dict(
        format="centre-split-1",
        split=split,
        development=development,
        source=digest(Path(__file__).read_bytes()),
        receipts=receipts,
    )
    sha = capture.write(
        folder / f"{split}.json", manifest, verify=verify or not acquire
    )
    return reports, sha


def fit(section):
    if set(section) != set(map(str, recording.DEVELOPMENT)):
        raise ValueError("fit requires all development routes")
    if any(set(x) != set(MAIN) for x in section.values()):
        raise ValueError("different calibration methods")
    result = {k: float(np.median([v[k] for v in section.values()])) for k in MAIN}
    if any(not np.isfinite(x) or not 0.8 <= x <= 1.2 for x in result.values()):
        raise ValueError("scale outside supported range")
    return result


def calibration(folder, expected):
    data = (folder / "dev-report.json").read_bytes()
    report = parse(data)
    if (
        expected != digest(data)
        or canonical(report) != data
        or report["format"] != "centre-metrics-1"
        or report["split"] != "dev"
        or report["source"] != digest((folder / "dev.json").read_bytes())
        or report["primary"] != PRIMARY
        or report["scales"] != fit(report["section_scales"])
    ):
        raise ValueError("different development fit")
    return report["scales"]


def score(root, folder, split, records, sha, development, *, verify=False):
    if set(records) != {(n, v) for n, v, _ in cases(split)}:
        raise ValueError("incomplete split")
    truth = {n: record.route(n).reference(root) for n, v in records if v == "original"}
    section_scales = None
    if split == "dev":
        section_scales = {
            str(n): {
                k: measure.ratio(
                    gps, measure.Chain.from_rows(records[n, "original"][k])
                )
                for k in MAIN
            }
            for n, (_, gps) in truth.items()
        }
        factors = fit(section_scales)
    else:
        factors = calibration(folder, development)
    results = defaultdict(dict)
    for (n, view), rows in records.items():
        initial, gps = truth[n]
        paired = {}
        for k, test in rows.items():
            if k == "stock":
                continue
            methods = dict(stock=rows["stock"], test=test)
            paired[k] = dict(
                factory=metrics.measurements(
                    methods, initial, gps, dict(stock=1.0, test=1.0)
                ),
                scaled=metrics.measurements(
                    methods, initial, gps, dict(stock=factors["stock"], test=factors[k])
                )
                if k in factors
                else None,
            )
        info = {}
        for k, r in rows.items():
            details = measure.overview(r)
            info[k] = {
                field: details[field]
                for field in ("attempts", "substituted", "longest_chain", "tracks")
            }
        results[str(n)][view] = dict(comparisons=paired, detector=info)
    decision = None
    if split == "eval":
        decision = {
            n: metrics.criteria(
                {
                    view: row["comparisons"][PRIMARY]["factory"]
                    for view, row in views.items()
                }
            )
            for n, views in results.items()
        }
    payload = dict(
        format="centre-metrics-1",
        split=split,
        source=sha,
        primary=PRIMARY,
        section_scales=section_scales,
        scales=factors,
        development=development,
        code={
            m.__name__: digest(Path(m.__file__).read_bytes())
            for m in (metrics, drift, measure, audit)
        },
        results=dict(results),
        decision=decision,
    )
    return capture.write(folder / f"{split}-report.json", payload, verify)


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("command", choices=("capture", "score"))
    for name in ("root", "prior", "folder"):
        p.add_argument(name, type=Path)
    p.add_argument("split", choices=("dev", "eval"))
    p.add_argument(
        "--development",
        help="SHA-256 of the sealed development report, required for eval",
    )
    p.add_argument("--verify", action="store_true")
    a = p.parse_args()
    timing.preflight()
    acquire = a.command == "capture"
    records, sha = gather(
        a.root,
        a.prior,
        a.folder,
        a.split,
        acquire=acquire,
        verify=a.verify,
        development=a.development,
    )
    if not acquire:
        sha = score(
            a.root, a.folder, a.split, records, sha, a.development, verify=a.verify
        )
    print(sha)


if __name__ == "__main__":
    main()
