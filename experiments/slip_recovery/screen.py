"""Rank simulated low-progress drives before rendering a single image.

The simulator poses and wheel rates here are for sampling only. Nothing in the
selection schema is a predictor input, including the original episode number.
"""

from __future__ import annotations
import argparse
from pathlib import Path
import numpy as np
from rover_dynamics import episodes as dynamics
from rover_replay.records import canonical, digest, seal
from wheel_localization.signals import RADIUS

TRAIN = ("train0", "train1", "train2", "train3")
TEST = ("test0", "test1")
PARTS = (*TRAIN, "dev", "cal", *TEST)
SETS = ("random", "hard")
SIZE = 4096
TAKE = 128
DT = 0.020


def seed(part, pilot):
    if part not in PARTS:
        raise ValueError("unknown simulation cohort")
    return (490811 if pilot else 490611) + PARTS.index(part)


def labels(traces):
    """Measure positive progress deficit, including sustained near-stalls.

    Use center speed magnitude to avoid labeling ordinary turns or lateral
    travel as standstill. Trim the start and coast. Require both a command and
    observed wheel motion for spin distance. All units SI.
    """
    dynamics.validate(traces)
    request = traces["commands"][:, 50:200].astype(float).mean(-1)
    rate = traces["rates"][:, 51:201].astype(float).mean(-1) * RADIUS
    points = traces["pose"][:, 50:201, :2].astype(float)
    speed = np.linalg.norm(np.diff(points, axis=1), axis=-1) / DT
    distance = np.maximum(np.minimum(rate, request) - speed, 0).sum(-1) * DT
    stopped = ((request > 0.35) & (rate > 0.20) & (speed < 0.10)).sum(-1) * DT
    return distance, stopped


def rank(distance, stopped, *, n, seed):
    """Sample uniform controls first. Order the remainder by a fixed score."""
    if (
        type(n) is not int
        or n <= 0
        or distance.ndim != 1
        or len(distance) < 2 * n
        or stopped.shape != distance.shape
        or not np.isfinite([distance, stopped]).all()
        or min(distance.min(), stopped.min()) < 0
    ):
        raise ValueError("invalid search pool")
    order = np.random.default_rng([seed, 385222]).permutation(len(distance))
    control = order[:n]
    rest = order[n:]
    score = distance + 0.4 * stopped
    indices = rest[np.argsort(-score[rest], kind="stable")[:n]]
    # Do not let the render sequence or texture assignment encode rank.
    hard = np.random.default_rng([seed, 4391]).permutation(indices)
    return dict(random=control.tolist(), hard=hard.tolist())


def identify(traces, j):
    return digest(
        b"".join(
            traces[k][j].astype("<f4", copy=False).tobytes() for k in dynamics.LAYOUT
        )
    )


def pool(root, part, *, pilot=False):
    import mujoco

    key = seed(part, pilot)
    path = root / part
    recipe, chunks, source = dynamics.inventory(path, "compound")
    total, take = (12, 2) if pilot else (SIZE, TAKE)
    expected = {
        f: digest(Path(dynamics.__file__).with_name(f).read_bytes())
        for f in (
            "scene.py",
            "run.py",
            "episodes.py",
            "snapshot.py",
            "placeholder.json",
        )
    }
    if (
        recipe["episodes"] != total
        or recipe["seed"] != key
        or recipe["chunk"] != 64
        or recipe["generator"] != expected
        or recipe["numpy"] != np.__version__
        or recipe["simulator"] != mujoco.mj_versionString()
    ):
        raise ValueError("simulation cohort or physics build changed")
    arrays = []
    identities = []
    for entry in chunks:
        x = dynamics.load_chunk(path, entry)
        arrays.append(np.stack(labels(x)))
        identities.extend(identify(x, j) for j in range(entry["count"]))
    d, s = np.concatenate(arrays, axis=-1)
    if len(set(identities)) != total:
        raise ValueError("duplicate physical drive")
    choices = rank(d, s, n=take, seed=key)

    def describe(i):
        return dict(
            original=i, physics=identities[i], spin_m=float(d[i]), stall_s=float(s[i])
        )

    return dict(
        format="slip-search-1",
        scope="synthetic",
        pilot=pilot,
        part=part,
        seed=key,
        population=total,
        count=take,
        source=source,
        code=digest(Path(__file__).read_bytes()),
        radius_m=RADIUS,
        profiles={
            k: np.percentile(x, [0, 5, 50, 90, 95, 99, 100]).tolist()
            for k, x in (("spin_m", d), ("stall_s", s))
        },
        examples={k: [describe(i) for i in ids] for k, ids in choices.items()},
    )


def publish(root, part, *, pilot=False, verify=False):
    path = root / part / "selection.json"
    plan = pool(root, part, pilot=pilot)
    data = canonical(plan) + b"\n"
    if verify:
        if path.read_bytes() != data:
            raise ValueError("changed slip selection")
    else:
        seal(path, data)
    return plan, digest(data)


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("root", type=Path)
    p.add_argument("parts", choices=PARTS, nargs="+")
    p.add_argument("--pilot", action="store_true")
    p.add_argument("--verify", action="store_true")
    a = p.parse_args()
    for part in a.parts:
        plan, key = publish(a.root, part, pilot=a.pilot, verify=a.verify)
        print(part, key, plan["count"], flush=True)


if __name__ == "__main__":
    main()
