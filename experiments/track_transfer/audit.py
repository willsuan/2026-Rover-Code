"""Recompute local displacements from the original CSV columns and reconcile the saved scores.

Independently reconstruct complete eligible rows, masks and local poses. No neural
inference or motion reader enters this calculation. The expected selection and
comparison hashes are supplied by the reviewer.
"""

from __future__ import annotations

import argparse
from collections import Counter
import csv
import io
import math
from pathlib import Path
import numpy as np

from rover_replay.records import digest, parse, canonical, seal
from . import recordings


def verified(path, expected):
    raw = path.read_bytes()
    if digest(raw) != expected:
        raise ValueError("unrecognized artifact " + path.name)
    return raw


def table(blob):
    rows = csv.DictReader(io.StringIO(blob.decode("ascii")))
    if rows.fieldnames != recordings.COLUMNS.split(","):
        raise ValueError("unexpected schema")
    stamps = []
    poses = []
    requests = []
    for row in rows:
        stamps.append(int(row["timestamp_ns"]))
        x, y, z, w = (float(row["quat_" + k]) for k in "xyzw")
        # atan2 of the horizontal components of the body's forward axis.
        psi = math.atan2(2 * (x * y + z * w), w * w + x * x - y * y - z * z)
        poses.append((complex(float(row["pos_x"]), float(row["pos_y"])), psi))
        requests.append((float(row["steering"]), float(row["speed"])))
    return stamps, poses, requests


def blocked(command):
    turn, speed = command
    return (2 * round(abs(turn) * 10000) + round(abs(speed) * 10000)) % 5 == 0


def relative(poses, start):
    origin, bearing = poses[start]
    rotation = complex(math.cos(bearing), -math.sin(bearing))
    for position, heading in poses[start + 1 : start + 21]:
        xy = (position - origin) * rotation
        yield (xy.real, xy.imag, math.remainder(heading - bearing, math.tau))


def rows(data, part):
    held = part in ("grass", "gravel")
    stamps = set()
    commands = set()
    spans = []
    records = []
    excluded = Counter()
    for i, (stem, (_, identity)) in enumerate(recordings.catalog(part).items()):
        if not stem.endswith("__running_state"):
            continue
        times, poses, actions = table(verified(data / (stem + ".csv"), identity))
        used = []
        for start in range(10, len(times) - 20, 1 if part == "fit" else 5):
            valid = abs(
                times[start + 20] - times[start] - 2_000_000_000
            ) <= 50_000_000 and all(
                70_000_000 <= times[j + 1] - times[j] <= 130_000_000
                for j in range(start - 10, start + 20)
            )
            if not valid:
                excluded["clock"] += 1
                continue
            if not held and any(map(blocked, actions[start - 10 : start + 21])):
                excluded["reserved"] += 1
                continue
            stamps.update(times[start - 10 : start + 21])
            used.extend((times[start - 10], times[start + 20]))
            window = actions[start : start + 20]
            commands.update(tuple(round(k, 6) for k in v) for v in window)
            changed = any(
                any(abs(x - y) > 0.01 for x, y in zip(a, b, strict=True))
                for a, b in zip(actions[start - 1 : start + 19], window, strict=True)
            )
            reserved = all(map(blocked, window))
            records.append((i, start, changed, reserved, list(relative(poses, start))))
        if used:
            spans.append((min(used), max(used)))
    return records, stamps, commands, spans, dict(excluded)


def independent_error(prediction, actual):
    z = prediction - actual
    end = z[:, -1]
    curve = np.hypot(z[:, :, 0], z[:, :, 1])
    return np.column_stack(
        (
            curve[:, -1],
            abs((end[:, 2] + math.pi) % math.tau - math.pi),
            curve.mean(axis=1),
            curve[:, 4],
            curve[:, 9],
            curve[:, 14],
        )
    )


def check(path, expected, records):
    report = parse(verified(path, expected))
    ids, steps, changes, reserve, truth = map(np.asarray, zip(*records, strict=True))
    expected_masks = dict(
        all=np.ones(len(ids), dtype=bool),
        reserve=reserve,
        transition=changes,
        steady=~changes,
    )
    raw = verified(path.with_suffix(".npz"), report["rows"])
    values = {}
    with np.load(io.BytesIO(raw), allow_pickle=False) as z:
        if (
            report["n"] != len(records)
            or not np.array_equal(ids, z["route"])
            or not np.array_equal(steps, z["index"])
        ):
            raise ValueError("changed sample coordinates")
        for group, mask in expected_masks.items():
            if not np.array_equal(mask, z["mask_" + group]):
                raise ValueError("wrong command group")
        for method, subsets in report["results"].items():
            residuals = independent_error(z["pose_" + method], truth)
            values[method] = residuals[:, 0]
            if not np.allclose(residuals, z["error_" + method], rtol=0, atol=1e-11):
                raise ValueError("inconsistent local displacement")
            for group, mask in expected_masks.items():
                target = subsets[group]
                x = residuals[mask]
                if not len(x):
                    if target is not None:
                        raise ValueError("unsupported subgroup")
                    continue
                metrics = x.mean(0).tolist() + [np.quantile(x[:, 0], 0.95)]
                published = [target["mean"][k] for k in report["columns"]] + [
                    target["p95_m"]
                ]
                if len(x) != target["n"] or not np.allclose(
                    metrics, published, atol=1e-11, rtol=0
                ):
                    raise ValueError("incorrect report summary")
    reference, learned = report["chosen"]
    delta = values[reference] - values[learned]
    section = report["comparisons"]["chosen"]["all"]
    if (
        int((delta > 0).sum()) != section["wins"]
        or abs(delta.mean() - section["gain_m"]) > 1e-11
    ):
        raise ValueError("wrong matched contrast")
    return dict(
        predictions=len(records) * len(values),
        comparators=len(values),
        command_changes=int(changes.sum()),
        reserved_only=int(reserve.sum()),
    )


def audit(data, folder, lock, choice, score):
    selected = parse(verified(lock, choice))
    if (folder / "selection.json").read_bytes() != lock.read_bytes():
        raise ValueError("different development lock")
    result = parse(verified(folder / "comparison.json", score))
    if (
        result["selection"] != choice
        or result["chosen"] != selected["chosen"]
        or result["hardware_approval"] is not False
    ):
        raise ValueError("inconsistent comparison")
    for name, fingerprint in result["summaries"].items():
        report = parse(verified(folder / (name + ".json"), fingerprint))
        verified(folder / (name + ".npz"), report["rows"])
        if (
            report["chosen"] != result["chosen"]
            or name != report["site"] + "-" + report["trial"]
        ):
            raise ValueError("trial identity")
    times = {}
    commands = {}
    spans = {}
    counts = {}
    for part in ("fit", "dev", "grass", "gravel"):
        records, times[part], commands[part], spans[part], excluded = rows(data, part)
        counts[part] = dict(
            used=len(records),
            distinct_timestamps=len(times[part]),
            files=len(spans[part]),
            excluded=excluded,
            command_count=len(commands[part]),
            shared_with_fit=len(commands[part] & commands["fit"]),
        )
        if part == "dev":
            key = selected["reference"]
            name = "development"
        elif part in ("grass", "gravel"):
            name = part + "-observed"
            key = result["summaries"][name]
        else:
            continue
        counts[part].update(check(folder / (name + ".json"), key, records))
    for a in times:
        for b in times:
            if a >= b:
                continue
            if times[a] & times[b] or any(
                left <= end and start <= right
                for left, right in spans[a]
                for start, end in spans[b]
            ):
                raise ValueError("overlapping observation periods")
    return dict(
        selection=choice, comparison=score, counts=counts, disjoint_periods=True
    )


def main():
    p = argparse.ArgumentParser(description=__doc__)
    for key in ("data", "evaluation", "selection", "output"):
        p.add_argument(key, type=Path)
    p.add_argument("--choice", required=True)
    p.add_argument("--score", required=True)
    a = p.parse_args()
    record = audit(a.data, a.evaluation, a.selection, a.choice, a.score)
    raw = canonical(record)
    seal(a.output, raw)
    print(record["counts"])
    print(digest(raw))


if __name__ == "__main__":
    main()
