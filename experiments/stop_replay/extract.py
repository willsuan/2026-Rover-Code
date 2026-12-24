"""Make the small checked-in replay from the full held-out experiments."""

from dataclasses import asdict
from pathlib import Path
import argparse

import numpy as np

from rover_replay.records import parse, canonical, digest, seal
from progress_study import flights, intervention

INDEX = 4
PART = "higher"
ARM = "rolling"


def extract(root):
    archive = flights.source(root / "progress", PART)
    if archive.recipe["seed"] != 735821 or archive.recipe["groups"] != 384:
        raise ValueError("full higher partition required")
    row, arrays = next(archive.read(index=INDEX))
    c = flights.course(735821, PART, INDEX)
    d = {k: x[flights.ARMS.index(ARM)] for k, x in arrays.items()}
    commands = d["commands"][::5]
    if (
        row["index"] != INDEX
        or row["reference"] != asdict(c.route)
        or not np.array_equal(d["intended"], c.route.sample(np.arange(411) / 5)[0])
        or not np.array_equal(commands.repeat(5, axis=0), d["commands"])
    ):
        raise ValueError("recorded control tape")
    fork_path = root / "progress-forks" / (PART + ".json")
    forks = parse(fork_path.read_bytes())
    cal = (root / "progress-calibration.json").read_bytes()
    if digest(cal) != forks["calibration"]:
        raise ValueError("calibration identity")
    (item,) = (x for x in forks["records"] if x["index"] == INDEX and x["arm"] == ARM)
    if item["group"] != "miss" or item["first_ms"] != -1:
        raise ValueError("original outcome")
    refs = {}
    for name, ms in (
        ("original", 8200),
        ("linear", 3800),
        ("linear_late", 4000),
        ("reach", 4800),
        ("reach_late", 5000),
    ):
        z, f = intervention.replay(c, d, ms // 20)
        key = digest(z.qpos.tobytes() + f.peak.tobytes())
        if name != "original":
            method = item["results"][name.split("_")[0]]
            delay = 200 if name.endswith("_late") else 0
            expected = method["outcomes"][str(delay)]
            if method["alarm_ms"] + delay != ms or canonical(
                intervention.measure(d, z, f, (ms - delay) // 20, ms // 20)
            ) != canonical(expected):
                raise ValueError("intervention mismatch")
        refs[name] = dict(cut_ms=ms, trajectory=key)
    return dict(
        format="stop-replay-1",
        source=dict(
            seed=735821,
            part=PART,
            index=INDEX,
            arm=ARM,
            calibration=digest(cal),
            branches=digest(fork_path.read_bytes()),
        ),
        ground=asdict(c.ground),
        motor=c.motor,
        route=asdict(c.route),
        noise=c.poses.tolist(),
        commands=commands.tolist(),
        reach_cutoff=parse(cal)["rules"]["reach"]["threshold"],
        cases=refs,
    )


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("root", type=Path)
    p.add_argument("path", type=Path)
    p.add_argument("--verify", action="store_true")
    args = p.parse_args()
    raw = canonical(extract(args.root)) + b"\n"
    if args.verify:
        if args.path.read_bytes() != raw:
            raise ValueError("fixture mismatch")
    else:
        seal(args.path, raw)
    print(digest(raw))


if __name__ == "__main__":
    main()
