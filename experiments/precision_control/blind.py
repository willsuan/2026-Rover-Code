"""Explain two rounding paths in fully blind position controls, after measurement."""

from __future__ import annotations

import argparse
import csv
import math
from io import StringIO
from pathlib import Path

import numpy as np
from rover_replay import local_motion
from rover_replay.geometry import Pose
from rover_replay.records import canonical, digest, parse, seal

from . import ledger as L

CSV = "blind.csv"
JSON = "blind.json"
HEADER = (
    "index",
    "first_change_ms",
    "max_prior_pose_m",
    "max_center_m",
    "same_arrival",
    "same_strike",
)
GROUPS = (
    ("local", "precision", "keyframe"),
    ("incumbent", "targeted", "targeted_native"),
)


def reconstruct(x, rounded):
    """Rebuild the same prior before and after rounding translational speed."""
    from .simulate import S

    origin = x["estimate"][0]
    local = local_motion.Reader("none")
    position = Pose(0.0, 0.0, 0.0)
    for i, velocity in enumerate(x["motion"]):
        u = x["commands"][5 * i : 5 * i + 5].mean(0).astype("f4")
        forward, left, omega = map(float, velocity)
        z = local.feed(tuple(map(float, u)), (), omega)
        if not np.array_equal(velocity[:2], np.array([z.forward, z.lateral], "f4")):
            raise ValueError("different velocity model in a blind history")
        if rounded:
            turn = omega * 0.1
            theta = position.yaw + 0.5 * turn
            c, s = math.cos(theta), math.sin(theta)
            position = Pose(
                position.x + 0.1 * (c * forward - s * left),
                position.y + 0.1 * (s * forward + c * left),
                position.yaw + turn,
            )
        else:
            position = z.pose
        if not np.array_equal(S.world(origin, position), x["estimate"][i + 1]):
            raise ValueError("different blind position integration")


def measure(local, native):
    ids = np.flatnonzero((local["commands"] != native["commands"]).any(1))
    tick = int(ids[0]) if len(ids) else None
    steps = tick // 5 if tick is not None else 82
    if not np.array_equal(local["motion"][:steps], native["motion"][:steps]):
        raise ValueError("different sensor velocity before first request change")
    gap = native["estimate"][: steps + 1, :2] - local["estimate"][: steps + 1, :2]
    displacement = native["poses"][:, :2] - local["poses"][:, :2]
    return (
        20 * tick if tick is not None else None,
        float(np.linalg.norm(gap, axis=1).max()),
        float(np.linalg.norm(displacement, axis=1).max()),
    )


def collect(root, manifest):
    import cv2
    from study_io import opencv
    from . import archive

    opencv.serial()
    cv2.setRNGSeed(30)
    stream = archive.source(root, "blind", archive.S.setup(True))
    if stream.inventory()[1] != manifest:
        raise ValueError("different blind cohort")
    rows = {}
    for row, x in stream.read():
        if x["received"].any() or x["supported"].any():
            raise ValueError("hidden exposure")
        pair = []
        for rounded, (arm, *others) in enumerate(GROUPS):
            j = L.ARMS.index(arm)
            for ref in others:
                k = L.ARMS.index(ref)
                if row["arms"][arm] != row["arms"][ref] or any(
                    not np.array_equal(v[j], v[k]) for v in x.values()
                ):
                    raise ValueError("unmatched blind integration family")
            values = {k: v[j] for k, v in x.items()}
            if not row["arms"][arm]["summary"]["declined"]:
                reconstruct(values, bool(rounded))
            pair.append(values)
        rows[row["index"]] = measure(*pair)
    return rows


def release(evidence, *, archive=None, verify=False):
    controls = L.read((evidence / L.CSV).read_bytes())["blind"]
    record = (evidence / L.JSON).read_bytes()
    source = parse(record)
    if digest((evidence / L.CSV).read_bytes()) != source["csv"]:
        raise ValueError("changed position outcomes")
    manifest = source["origin"]["manifests"]["blind"]
    if archive is not None:
        rows = collect(archive, manifest)
    else:
        lines = csv.reader(StringIO((evidence / CSV).read_text(encoding="ascii")))
        if tuple(next(lines, ())) != HEADER:
            raise ValueError("different blind columns")
        rows = {
            int(i): (int(t) if t else None, float(p), float(d))
            for i, t, p, d, _, _ in lines
        }
    text = StringIO()
    writer = csv.writer(text, lineterminator="\n")
    writer.writerow(HEADER)
    changes = 0
    labels = []
    active = []
    if len(rows) != len(controls):
        raise ValueError("blind request count")
    for i, trial in enumerate(controls):
        a, b = trial["local"], trial["incumbent"]
        t, p, d = rows[i]
        if (
            not (0 <= p < 100 and 0 <= d < 100)
            or (t is not None and (t % 100 or not 200 <= t < 7200 or a["declined"]))
            or (t is None and d)
        ):
            raise ValueError("invalid blind control measurements")
        same = [int(a[k] == b[k]) for k in ("success", "strike")]
        writer.writerow([i, t, p, d, *same])
        if not a["declined"]:
            active.append((p, d))
        labels.append(same)
        changes += t is not None
    data = text.getvalue().encode("ascii")
    p, d = np.asarray(active).T
    raw = (
        canonical(
            dict(
                format="blind-rounding-1",
                scope="synthetic",
                supplementary=True,
                comparison=digest(record),
                manifest=manifest,
                csv=digest(data),
                groups=GROUPS,
                requests=len(controls),
                departures=len(active),
                different_requests=changes,
                same_arrival=int(np.sum(np.array(labels)[:, 0])),
                same_strike=int(np.sum(np.array(labels)[:, 1])),
                max_prior_pose_m=L.describe(p),
                max_center_m=L.describe(d),
            )
        )
        + b"\n"
    )
    for name, expected in ((CSV, data), (JSON, raw)):
        if verify or archive is None:
            if (evidence / name).read_bytes() != expected:
                raise ValueError("different blind evidence")
        else:
            seal(evidence / name, expected)
    return digest(raw)


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("evidence", type=Path)
    p.add_argument("--archive", type=Path)
    p.add_argument("--verify", action="store_true")
    print(release(**vars(p.parse_args())))


if __name__ == "__main__":
    main()
