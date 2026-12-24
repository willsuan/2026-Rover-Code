"""Produce paired synthetic observations, then label the measured regions."""

from __future__ import annotations
from dataclasses import asdict
from pathlib import Path
import argparse
import io
import numpy as np
import cv2 as cv
from study_io.blocks import Archive
from rover_replay.records import digest, natural
from grip_depth import pair_review
from grasp_revisit import recording as R, trial as T
from grip_search import archive as previous
from low_obstacles import archive as A, reference
from . import measure as M


FIT = tuple(f"fit{j}" for j in range(4))
PARTS = {
    **dict.fromkeys(FIT, 720),
    "dev": 360,
    "cal": 384,
    "test": 720,
    "small": 720,
    "pattern": 720,
}
LAYOUTS = (*A.CASES, "small", "small")
BOTH = ("cal", "test", "small", "pattern")


def count(name, pilot):
    if name not in PARTS:
        raise ValueError("unknown surface cohort")
    return (24 if name in BOTH else 30) if pilot else PARTS[name]


def fixture(name, index, pilot):
    natural(index, 0, count(name, pilot) - 1)
    part = "small" if name == "pattern" else name
    seed = (82109000 if pilot else 82011000) + 2000 * list(PARTS).index(part) + index
    style = T.scene.DISTORTIONS[index % 6]
    layout = LAYOUTS[((index + index // 6) if pilot else index // 6) % len(LAYOUTS)]
    if name == "cal":
        layout = "empty"
    elif name in ("small", "pattern"):
        layout = "small"
    scene = (
        previous.Small(seed, "low", style)
        if layout == "small"
        else T.Scene(seed, layout, style)
    )
    lengths = (5, 9) if name in BOTH else (5 + 4 * ((index + index // 60) % 2),)
    return scene, layout, lengths


def pattern(rgb, seed):
    # Static camera-fixed color contamination. This stress deliberately leaves
    # ranges and timing alone, so it must preserve all range-only results.
    rng = np.random.default_rng([seed, 380198])
    out = np.empty_like(rgb)
    for i in range(2):
        spots = rng.normal(0, 23, (56, 56, 3)).astype(np.float32)
        field = cv.resize(spots, (160, 160), interpolation=cv.INTER_CUBIC)
        out[i] = np.clip(rgb[i] + np.rint(field), 0, 255).astype("u1")
    return out


def images(item, lengths, changed):
    if lengths == (5,):
        spec, raw = pair_review.encoded_fixture(
            item.seed, item.style, item.label, False, barriers=item.obstacles()
        )
    else:
        spec, raw = item.images()
    fingerprint = digest(raw)
    if fingerprint != spec["sha256"]:
        raise ValueError("changed images")
    with np.load(io.BytesIO(raw), allow_pickle=False) as a:
        rgb, z = a["rgb"], a["depth"]
    if changed:
        rgb = pattern(rgb, item.seed)
    if lengths == (5,):
        initial = tuple(pair_review.prepare(spec, rgb, z))
        pairs = {5: initial}
    else:
        record = R.prepare(spec, rgb, z)
        pairs = {5: record.initial, 9: record.final}
    return rgb, z, pairs, fingerprint


def observation(pair, rgb, z, evaluate):
    try:
        basis, raw = M.measure(pair, rgb, z)
        probe, loc = None, ()
        if evaluate:
            original, values = M.G.measure(pair)
            if original != basis:
                raise ValueError("inconsistent observations")
            probe, loc = A.probes(pair, basis, values)
        return basis, raw, probe, loc, ""
    except ValueError as exc:
        return None, None, None, (), str(exc)


def layout(n):
    return dict(
        inputs=("<f2", (n, *M.LAYOUT)),
        coverage=("u1", (n, M.G.HEIGHT, M.G.WIDTH)),
        valid=("u1", (n,)),
        scores=("<f4", (n, len(A.OFFSETS), 2)),
        conflict=("u1", (n, len(A.OFFSETS))),
    )


def collect(name, i, pilot):
    item, case, sizes = fixture(name, i, pilot)
    rgb, z, pairs, fingerprint = images(item, sizes, name == "pattern")
    measurements = [
        observation(pairs[n], rgb[:, :n], z[:, :n], name in BOTH) for n in sizes
    ]
    # The obstacle list has no path into the observation routines.
    boxes = reference.obstacles(item)
    x = {k: np.zeros(shape, dtype) for k, (dtype, shape) in layout(len(sizes)).items()}
    issues = []
    for j, (b, features, probe, loc, reason) in enumerate(measurements):
        issues.append(reason)
        if b is None:
            continue
        x["valid"][j] = 1
        x["inputs"][j] = features
        x["coverage"][j] = reference.target(boxes, b)
        if probe is not None:
            x["scores"][j] = probe
            x["conflict"][j] = [reference.hit(boxes, k) for k in loc]
    return dict(
        index=i,
        scene=asdict(item),
        layout=case,
        frames=list(sizes),
        issues=issues,
        original=fingerprint,
        color=digest(rgb.tobytes()),
        depth=digest(z.tobytes()),
    ), x


def check(x, n, windows):
    spec = layout(windows)
    if set(x) != set(spec):
        raise ValueError("missing surface features")
    for k, (dtype, shape) in spec.items():
        if (
            x[k].shape != (n, *shape)
            or x[k].dtype != np.dtype(dtype)
            or not np.isfinite(x[k]).all()
        ):
            raise ValueError("invalid surface archive")
    a = x["inputs"]
    if (
        x["valid"].max() > 1
        or x["conflict"].max() > 1
        or x["coverage"].max() > 16
        or not np.isin(x["scores"][..., 0], (0.0, 1.0)).all()
        or any(v[x["valid"] == 0].any() for v in x.values())
        or (a[:, :, :, 0] < 0).any()
        or (a[:, :, :, 4:7] < 0).any()
        or (a[:, :, :, 4:7] > 1).any()
        or (np.abs(a) > 512).any()
    ):
        raise ValueError("inconsistent surface record")


def code():
    return {
        **A.code(),
        **{
            k: digest(Path(m.__file__).read_bytes())
            for k, m in (
                ("source_generator", A),
                ("small", previous),
                ("measurement", M),
            )
        },
        "archive_surface": digest(Path(__file__).read_bytes()),
    }


def repository(root, name, pilot):
    windows = len(fixture(name, 0, pilot)[2])
    recipe = dict(
        format="surface-burst-1",
        scope="synthetic",
        pilot=pilot,
        part=name,
        windows=windows,
        chunk=6 if pilot else 12,
        groups=count(name, pilot),
        code=code(),
        numpy=np.__version__,
        opencv=cv.__version__,
    )
    return Archive(root / name, recipe, lambda data, n: check(data, n, windows))


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("root", type=Path)
    p.add_argument("parts", choices=PARTS, nargs="+")
    p.add_argument("--pilot", action="store_true")
    p.add_argument("--verify", action="store_true")
    a = p.parse_args()
    cv.setNumThreads(1)
    for k in a.parts:
        src = repository(a.root, k, a.pilot)
        key = src.publish(
            lambda i: collect(k, i, a.pilot),
            verify=a.verify,
            progress=lambda n, t: print(
                k, n, src.recipe["groups"], round(t, 2), flush=True
            ),
        )
        print(k, key, flush=True)


if __name__ == "__main__":
    main()
