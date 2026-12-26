"""Check the physical prefix and compare each policy against its own original images."""

from __future__ import annotations

import argparse
import csv
from io import StringIO
from pathlib import Path

import numpy as np
from rover_dynamics.scores import paired
from rover_replay.records import canonical, digest, parse, seal

from . import ledger
from .velocity import ledger as velocity_ledger

PARTS = ("restored", "bands", "soft", "glare", "blind", "raised", "lowered", "pitch")
HEADER = ("part", "index", "arm", "first_pair_ms", "first_request_ms")
CSV = "image_changes.csv"
JSON = "image_changes.json"


def onset(x):
    ids = np.flatnonzero(x)
    return int(ids[0]) if len(ids) else None


def clocks(pair, request):
    if pair is not None and (pair % 100 or not 0 <= pair <= 8200):
        raise ValueError("exposure clock")
    if request is not None and (
        pair is None
        or request % 100
        or request >= 7200
        or request < max(200, 200 * ((pair + 199) // 200))
    ):
        raise ValueError("request predates usable evidence")


def times(before, after):
    """Only compare evidence while both plants receive equal inputs."""
    for name in ("up", "intended"):
        if not np.array_equal(before[name], after[name]):
            raise ValueError("different initial conditions")
    photo = onset(
        (before["pixels"] != after["pixels"]).any(1)
        | (before["received"] != after["received"])
    )
    command = onset((before["commands"] != after["commands"]).any(1))
    pair_ms = None if photo is None else 100 * photo
    request_ms = None if command is None else 20 * command
    clocks(pair_ms, request_ms)
    end = len(before["commands"]) if command is None else command
    for name in ("gyro", "poses", "tilt", "low", "belly", "peak"):
        stop = end if name == "peak" else end + 1
        if not np.array_equal(before[name][:stop], after[name][:stop]):
            raise ValueError("physical difference before request change")
    n = len(before["estimate"]) if photo is None else photo
    # A new even observation can jointly update the preceding two intervals.
    # Only compare complete pairs sealed before that exposure.
    m = 2 * max((n - 1) // 2, 0)
    if not np.array_equal(
        before["estimate"][: max(n, 1)], after["estimate"][: max(n, 1)]
    ) or not np.array_equal(before["motion"][:m], after["motion"][:m]):
        raise ValueError("changed sensor output before exposure")
    if photo is None and any(
        not np.array_equal(x, after[k]) for k, x in before.items()
    ):
        raise ValueError("different evidence without an image intervention")
    return pair_ms, request_ms


def render(root, origin, pilot, velocity):
    import cv2
    from study_io import opencv
    from . import archive, simulate
    from .velocity import archive as second

    opencv.serial()
    cv2.setRNGSeed(30)
    bank = simulate.S.setup(True)
    source = second if velocity else archive
    streams = {k: source.source(root, k, bank, pilot) for k in ("combined", *PARTS)}
    for k, stream in streams.items():
        if stream.inventory()[1] != origin["manifests"][k]:
            raise ValueError("different intervention source")
    result = StringIO()
    writer = csv.writer(result, lineterminator="\n")
    writer.writerow(HEADER)
    for name in PARTS:
        base = streams["combined"].read()
        current = streams[name]
        for row, raw in current.read():
            previous, x = next(base)
            if any(
                row[k] != previous[k]
                for k in ("index", "first", "reference", "perturbations")
            ):
                raise ValueError("unmatched observation histories")
            for j, arm in enumerate(current.recipe["arms"]):
                a = {k: v[j] for k, v in x.items()}
                b = {k: v[j] for k, v in raw.items()}
                writer.writerow([name, row["index"], arm, *times(a, b)])
    return result.getvalue().encode("ascii")


def contrast(a, b, events):
    for old, new, (photo, changed) in zip(a, b, events, strict=True):
        if old["declined"] != new["declined"] or old["rerouted"] != new["rerouted"]:
            raise ValueError("different departure")
        if old["declined"] and photo is not None:
            raise ValueError("observation after decline")
        if changed is None:
            fields = (
                *ledger.COUNTS,
                *ledger.TIMES,
                "end_m",
                "end_yaw_rad",
                "tracking_m",
                "variation_mps",
                "peak_n",
            )
            if any(old[k] != new[k] for k in fields):
                raise ValueError("physical change without a different request")
        elif any(
            x["hold_ms"] is not None and x["hold_ms"] <= changed for x in (old, new)
        ):
            raise ValueError("different request after inhibition")

    def flags(rows):
        return {
            k: np.array([r[k] for r in rows])
            for k in ("success", "strike", "unsettled", "held_after_start")
        }

    original, new = flags(a), flags(b)

    def count(key):
        return dict(
            original=int(original[key].sum()),
            intervention=int(new[key].sum()),
            gained=np.flatnonzero(new[key] & ~original[key]).tolist(),
            lost=np.flatnonzero(original[key] & ~new[key]).tolist(),
        )

    return dict(
        n=len(a),
        started=sum(not z["declined"] for z in a),
        changed_images=sum(t is not None for t, _ in events),
        changed_requests=sum(t is not None for _, t in events),
        success=count("success"),
        strike=count("strike"),
        intervention_minus_combined=paired(new, original)["candidate_minus_reference"],
    )


def summarize(data, evidence, pilot, velocity):
    module = velocity_ledger if velocity else ledger
    panels = module.read(evidence, pilot)
    stream = csv.reader(StringIO(data.decode("ascii")))
    if tuple(next(stream, ())) != HEADER:
        raise ValueError("event fields")
    out = {}
    for part in PARTS:
        events = {arm: [] for arm in module.ARMS}
        for index in range(len(panels[part])):
            for arm in module.ARMS:
                fields = next(stream, [])
                if len(fields) != 5 or fields[:3] != [part, str(index), arm]:
                    raise ValueError("event order")
                t = tuple(int(v) if v else None for v in fields[3:])
                clocks(*t)
                if arm == "local" and t != (None, None):
                    raise ValueError("local control changed")
                events[arm].append(t)
        out[part] = {}
        for arm, pairs in events.items():
            old = [r[arm] for r in panels["combined"][: len(pairs)]]
            new = [r[arm] for r in panels[part]]
            out[part][arm] = contrast(old, new, pairs)
    if next(stream, None) is not None:
        raise ValueError("extra event")
    return out


def release(evidence, out, *, archive=None, velocity=False, pilot=False, verify=False):
    module = velocity_ledger if velocity else ledger
    key = module.verify(evidence, pilot)
    origin = parse((evidence / ledger.JSON).read_bytes())["origin"]
    if archive is None:
        events = (out / CSV).read_bytes()
    else:
        events = render(archive, origin, pilot, velocity)
    report = dict(
        format="precision-image-changes-1",
        scope="synthetic",
        pilot=pilot,
        source=key,
        csv=digest(events),
        supplementary=True,
        bootstrap=dict(samples=4000, seed=2731),
        panels=summarize(events, (evidence / ledger.CSV).read_bytes(), pilot, velocity),
    )
    raw = canonical(ledger.rounded(report)) + b"\n"
    for name, content in ((CSV, events), (JSON, raw)):
        if verify or archive is None:
            if (out / name).read_bytes() != content:
                raise ValueError("changed intervention evidence")
        else:
            seal(out / name, content)
    return digest(raw)


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("evidence", type=Path)
    p.add_argument("out", type=Path)
    p.add_argument("--archive", type=Path)
    for flag in ("velocity", "pilot", "verify"):
        p.add_argument("--" + flag, action="store_true")
    print(release(**vars(p.parse_args())))


if __name__ == "__main__":
    main()
