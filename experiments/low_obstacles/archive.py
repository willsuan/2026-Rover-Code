"""Balanced camera pairs and separate labels for shallow-obstacle detection."""

from __future__ import annotations
from dataclasses import asdict
from pathlib import Path
import argparse
import cv2
import numpy as np

from rover_replay.clock import Stamp
from rover_replay.records import canonical, digest, natural
from grip_depth import scene, head_data, clearance, barriers
from grasp_revisit import trial as T, archive as source
from study_io import blocks
from . import geometry as G, reference as labels


FIT = tuple(f"fit{k}" for k in range(4))
SIZES = {**dict.fromkeys(FIT, 768), "dev": 384, "cal": 384, "test": 768}
CASES = (*barriers.CASES, *T.SHIFTS)
OFFSETS = (-0.032, -0.024, -0.016, -0.008, 0.0, 0.008, 0.016, 0.024, 0.032)


def count(name, pilot):
    return (12 if name == "cal" else 24) if pilot else SIZES[name]


def fixture(name, index, *, pilot=False):
    if name not in SIZES:
        raise ValueError("unknown low obstacle cohort")
    natural(index, 0, count(name, pilot) - 1)
    seed = (72149000 if pilot else 72021000) + 2000 * list(SIZES).index(name) + index
    style = scene.DISTORTIONS[index % 6]
    case = "empty" if name == "cal" else CASES[(index // 6) % 8]
    if pilot and name != "cal":
        case = CASES[(index + index // 6) % 8]
    lengths = (
        (5, 9)
        if name in ("cal", "test")
        else ((5,) if (index // 48 + index) % 2 == 0 else (9,))
    )
    return T.Scene(seed, case, style), lengths


def images(item, lengths):
    signature = []
    result = {n: [] for n in lengths}
    for i, look in enumerate(head_data.LOOKS):

        def take(first, count):
            return scene.sequence(
                item.seed,
                item.label,
                item.style,
                look=look,
                sample=first,
                count=count,
                barriers=item.obstacles(),
            )[0]

        frames = take(1 + 8 * i, 5)
        if 9 in lengths:
            frames += take(17 + 4 * i, 4)
        for f in frames:
            signature.append(digest(f.depth.tobytes() + f.rgb.tobytes()))
        key = f"static-{i}"
        series = tuple(
            head_data.Exposure(Stamp(1, j * 20, 1), j + 1, key, True, v)
            for j, v in enumerate(frames)
        )
        rig = scene.calibration(item.seed, item.style, look=look)
        for n in lengths:
            snap = head_data.observe(
                series[:n], 20 * n - 10, 1, rig, key, i, registered=True
            )
            result[n].append(snap)
    return result, digest(canonical(signature))


def probes(pair, frame, raw):
    cloud = clearance.cloud(pair)
    observed = []
    locations = []
    for shift in OFFSETS:
        q = G.Basis(*frame.table(shift, 0.0), frame.angle)
        base = clearance.check(cloud, q)
        try:
            value = G.statistic(raw, G.mask(frame, q))
        except ValueError:
            value = -1000.0
        observed.append((float(base.outcome == "clear"), value))
        locations.append(q)
    return np.asarray(observed, "f4"), locations


def observe(pair, condition):
    try:
        frame, raw = G.measure(pair)
    except ValueError as err:
        return None, None, None, (), str(err)
    readings, loc = probes(pair, frame, raw) if condition else (None, ())
    return frame, raw, readings, loc, ""


def collect(name, index, *, pilot=False):
    item, sizes = fixture(name, index, pilot=pilot)
    pairs, signal = images(item, sizes)
    measurements = [observe(pairs[t], name in ("cal", "test")) for t in sizes]
    # No obstacle list is used between the image boundary and this point.
    boxes = labels.obstacles(item)
    n = len(sizes)
    x = dict(
        inputs=np.zeros((n, 2, G.CHANNELS, G.HEIGHT, G.WIDTH), "<f4"),
        coverage=np.zeros((n, G.HEIGHT, G.WIDTH), "u1"),
        valid=np.zeros(n, "u1"),
        scores=np.zeros((n, len(OFFSETS), 2), "<f4"),
        conflict=np.zeros((n, len(OFFSETS)), "u1"),
    )
    reasons = []
    for j, (f, raw, readings, locations, reason) in enumerate(measurements):
        reasons.append(reason)
        if f is None:
            continue
        x["valid"][j] = 1
        x["inputs"][j] = raw
        x["coverage"][j] = labels.target(boxes, f)
        if readings is not None:
            x["scores"][j] = readings
            x["conflict"][j] = [labels.hit(boxes, t) for t in locations]
    return dict(
        index=index,
        scene=asdict(item),
        frames=list(sizes),
        signal=signal,
        issues=reasons,
    ), x


def check(x, n, windows):
    shape = (n, windows)
    spec = {
        "inputs": ("<f4", (*shape, 2, G.CHANNELS, G.HEIGHT, G.WIDTH)),
        "coverage": ("u1", (*shape, G.HEIGHT, G.WIDTH)),
        "valid": ("u1", shape),
        "scores": ("<f4", (*shape, len(OFFSETS), 2)),
        "conflict": ("u1", (*shape, len(OFFSETS))),
    }
    if set(x) != set(spec):
        raise ValueError("unknown obstacle fields")
    for k, (dtype, size) in spec.items():
        if (
            x[k].shape != size
            or x[k].dtype != np.dtype(dtype)
            or not np.isfinite(x[k]).all()
        ):
            raise ValueError("corrupt registration")
    if (
        x["coverage"].max() > 16
        or x["valid"].max() > 1
        or x["conflict"].max() > 1
        or not np.isin(x["scores"][..., 0], [0.0, 1.0]).all()
        or any(a[x["valid"] == 0].any() for a in x.values())
    ):
        raise ValueError("invalid measured window")


def code():
    return {
        **source.code(),
        "grasp_archive": digest(Path(source.__file__).read_bytes()),
        "generator": digest(Path(__file__).read_bytes()),
        "projection": digest(Path(G.__file__).read_bytes()),
        "label": digest(Path(labels.__file__).read_bytes()),
    }


def repository(root, name, pilot):
    n = count(name, pilot)
    windows = len(fixture(name, 0, pilot=pilot)[1])
    conf = dict(
        format="low-obstacles-1",
        scope="synthetic",
        pilot=pilot,
        groups=n,
        chunk=4 if pilot else 12,
        part=name,
        windows=windows,
        code=code(),
        numpy=np.__version__,
        opencv=cv2.__version__,
    )
    return blocks.Archive(root / name, conf, lambda x, k: check(x, k, windows))


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("root", type=Path)
    p.add_argument("parts", choices=SIZES, nargs="+")
    p.add_argument("--pilot", action="store_true")
    p.add_argument("--verify", action="store_true")
    args = p.parse_args()
    cv2.setNumThreads(1)
    for name in args.parts:
        folder = repository(args.root, name, args.pilot)
        key = folder.publish(
            lambda i: collect(name, i, pilot=args.pilot),
            verify=args.verify,
            progress=lambda n, t: print(
                name, n, folder.recipe["groups"], round(t, 1), flush=True
            ),
        )
        print(name, key, flush=True)


if __name__ == "__main__":
    main()
