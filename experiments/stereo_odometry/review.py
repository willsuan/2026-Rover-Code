"""Recalculate trajectory scores from saved increments, with optional survey checks."""

from __future__ import annotations
import argparse
import json
from pathlib import Path
import numpy as np

from . import devon
from .audit import digest, score, reference


def _match(measured, reported):
    if isinstance(measured, dict):
        if not isinstance(reported, dict) or measured.keys() != reported.keys():
            raise ValueError("score_schema")
        for k, v in measured.items():
            _match(v, reported[k])
    elif isinstance(measured, list):
        if not isinstance(reported, list) or len(reported) != len(measured):
            raise ValueError("score_shape")
        if measured and isinstance(measured[0], dict):
            for a, b in zip(measured, reported, strict=True):
                _match(a, b)
        elif np.shape(measured) != np.shape(reported) or not np.allclose(
            measured, reported, rtol=1e-9, atol=1e-8
        ):
            raise ValueError("score_mismatch")
    elif isinstance(measured, float):
        if type(reported) is not float or not np.isclose(
            measured, reported, rtol=1e-9, atol=1e-8
        ):
            raise ValueError("score_mismatch")
    elif type(measured) is not type(reported) or measured != reported:
        raise ValueError("score_mismatch")


def _rotation(data):
    rot = np.asarray(data, dtype=float)
    if (
        rot.shape != (3, 3)
        or not np.isfinite(rot).all()
        or np.linalg.det(rot) < 0.99999
        or not np.allclose(rot.T @ rot, np.eye(3), atol=1e-6)
    ):
        raise ValueError("orientation")
    return rot


def recompute(data, rows, initial, gps):
    if digest(rows) != data["decision_digest"]:
        raise ValueError("decisions_changed")
    _match(
        float(np.linalg.norm(np.diff(gps, axis=0), axis=1).sum()), data["distance_m"]
    )
    if (
        not rows
        or not data["scores"]
        or any(row["methods"].keys() != data["scores"].keys() for row in rows)
    ):
        raise ValueError("method_set")
    result = {}
    for key in data["scores"]:
        computed = score(rows, initial, gps, key)
        _match(computed, data["scores"][key])
        result[key] = {
            k: computed[k]
            for k in (
                "accepted",
                "intervals",
                "continuous",
                "end_error_m",
                "end_horizontal_m",
            )
        }
    return result


def check(parent, derived=None, source=None):
    """Survey coordinates in a report cannot by themselves attest provenance."""
    number = parent["sequence"]
    first, last = devon.SEQUENCES[number]
    inputs = parent["rows"]
    expected = {
        name: devon.HASHES[name]
        for name in ("rover-traverse-logs.zip", devon.name(number))
    }
    if (
        parent["scope"] != "devon-island-stereo-increments"
        or parent["source"] != devon.SITE
        or parent["files"] != expected
        or len(inputs) != last - first
        or parent["initial_frame"] != first
        or parent["final_frame"] != last
    ):
        raise ValueError("audit_scope")
    initial = _rotation(parent["initial_rotation"])
    gps = np.asarray(parent["gps_relative_enu"], dtype=float)
    if (
        gps.shape != (len(inputs) + 1, 3)
        or not np.isfinite(gps).all()
        or np.any(gps[0] != 0.0)
    ):
        raise ValueError("survey_shape")
    gaps = []
    for i, row in enumerate(inputs):
        if (
            row["first"] != first + i
            or row["second"] != first + i + 1
            or type(row["delta_us"]) is not int
            or row["delta_us"] < 1
            or type(row["matching_ns"]) is not int
            or row["matching_ns"] < 0
            or type(row["tracks"]) is not int
            or row["tracks"] < 0
        ):
            raise ValueError("frame_sequence")
        gap = row["delta_us"] > 3_000_000
        if gap:
            gaps.append(i)
        for m in row["methods"].values():
            if (
                type(m["accepted"]) is not bool
                or type(m["solve_ns"]) is not int
                or m["solve_ns"] < 0
                or gap != (m.get("reason") == "capture_gap")
                or gap
                and m["accepted"]
            ):
                raise ValueError("capture_gap")
    if source is not None:
        rot, truth = reference(source, number)
        stamps = devon.times(source, number)
        if not (
            np.allclose(initial, rot, atol=1e-10, rtol=0)
            and np.allclose(truth, gps, atol=1e-10, rtol=0)
            and np.array_equal(np.diff(stamps), [r["delta_us"] for r in inputs])
        ):
            raise ValueError("survey_mismatch")
    output = dict(
        sequence=number,
        source_logs_checked=source is not None,
        gaps=gaps,
        parent=recompute(parent, inputs, initial, gps),
    )
    if derived is None:
        return output
    if (
        derived["sequence"] != number
        or derived["source"] != devon.SITE
        or derived["inputs"] != parent["decision_digest"]
        or derived["method"] not in parent["scores"]
    ):
        raise ValueError("unmatched_audit")
    if derived["scope"] == "devon-secondary-contiguous-section":
        if (
            number != 21
            or gaps != [0, 851, 852]
            or derived["start_frame"] != 48125
            or derived["end_frame"] != 48975
        ):
            raise ValueError("exclusions")
        _match(
            [
                dict(
                    first=inputs[i]["first"],
                    second=inputs[i]["second"],
                    gap_us=inputs[i]["delta_us"],
                )
                for i in gaps
            ],
            derived["excluded"],
        )
        anchor = derived["orientation_only"]
        if (
            not 40 <= anchor["inliers"] <= anchor["candidates"]
            or anchor["inliers"] < 0.6 * anchor["candidates"]
            or anchor["cells"] < 6
            or not 0 <= anchor["p95_px"] <= 0.75
        ):
            raise ValueError("orientation_support")
        initial = initial @ _rotation(anchor["relative_rotation"])
        inputs = inputs[1:851]
        gps = gps[1:852] - gps[1]
        _match(initial.tolist(), derived["initial_rotation"])
        _match(gps.tolist(), derived["gps_relative_enu"])
    elif derived["scope"] != "devon-independent-attitude":
        raise ValueError("derived_scope")
    rows = derived["rows"]
    disconnected = False
    for a, b in zip(inputs, rows, strict=True):
        if (
            any(
                a[key] != b[key]
                for key in ("first", "second", "delta_us", "tracks", "matching_ns")
            )
            or a["methods"][derived["method"]] != b["methods"]["vision"]
            or set(b["methods"]) != {"vision", "tilt", "tilt_sun"}
        ):
            raise ValueError("changed_initial_measurement")
        disconnected = disconnected or not b["methods"]["vision"]["accepted"]
        for method in ("tilt", "tilt_sun"):
            if b["methods"][method]["accepted"] != (not disconnected):
                raise ValueError("broken_visual_chain")
    output["derived"] = recompute(derived, rows, initial, gps)
    return output


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("parent", type=Path)
    p.add_argument("derived", type=Path, nargs="?")
    p.add_argument(
        "--source", type=Path, help="local directory with original log archive"
    )
    a = p.parse_args()
    result = check(
        json.loads(a.parent.read_bytes()),
        json.loads(a.derived.read_bytes()) if a.derived else None,
        a.source,
    )
    print(json.dumps(result, sort_keys=True, allow_nan=False))
