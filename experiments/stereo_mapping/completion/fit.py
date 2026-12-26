"""Train appearance-only controls on the existing, buffered development routes."""

from argparse import ArgumentParser
from pathlib import Path

import cv2 as cv
import numpy as np

from rover_replay.records import canonical, digest, parse, seal
from stereo_odometry import motion
from stereo_odometry.window.source import resolve
from study_io.opencv import serial
from .. import collect, filter, memory, synthetic
from . import KINDS, bank, mixture


def identity():
    return dict(
        parent=synthetic.identity(),
        completion={
            name: digest((Path(__file__).parent / name).read_bytes())
            for name in (
                "__init__.py",
                "bank.py",
                "fit.py",
                "mixture.py",
                "PROTOCOL.md",
                "../train.py",
            )
        },
    )


def examples(root, split):
    route = resolve(collect.ROUTES[split])
    cv.setRNGSeed(collect.SEED)
    rng = np.random.default_rng(1871)
    every = 2 if split == "fit" else 4
    rows = []
    groups = []
    history = None
    last = 0
    for index, stamp, pair in route.frames(root):
        if not collect.selected(split, index):
            history = None
            continue
        step = None
        if history is not None and stamp - last <= collect.GAP_US:
            try:
                step = memory.predict(history, pair.left)
            except motion.Lost:
                pass
        if step is not None and (index - route.first) % every == 0:
            sites = bank.describe(
                history.pair, pair.left, step, rng=rng, limit=collect.SAMPLES
            )
            target = pair.right.ravel()[sites.indices]
            rows.append(np.column_stack((sites.data, target)))
            groups.append([index, len(target), int(sites.border.sum())])
            if len(groups) % 100 == 0:
                print(split, "sampled intervals", len(groups), flush=True)
        history = memory.update(pair, step)
        last = stamp
    values = np.concatenate(rows)
    info = dict(
        section=route.number,
        archive=route.archive,
        intervals=groups,
        samples=len(values),
        sha256=digest(values.tobytes()),
    )
    print(split, len(values), len(groups), flush=True)
    return (values[:, :-1], values[:, -1]), info


def load(output, parent):
    path = output / "completion.json"
    if path.stat().st_size > 500000:
        raise ValueError("oversized appearance model")
    raw = path.read_bytes()
    data = parse(raw)
    if (
        canonical(data) != raw
        or data["parent"] != parent
        or data["source"] != identity()
        or data["columns"] != list(bank.COLUMNS)
        or set(data["models"]) != set(KINDS)
    ):
        raise ValueError("changed completion bundle")
    for split in collect.ROUTES:
        info = data[split]
        route = resolve(collect.ROUTES[split])
        last = route.first
        total = 0
        for i, count, border in info["intervals"]:
            if not (
                last < i <= route.last
                and collect.selected(split, i)
                and collect.selected(split, i - 1)
                and 0 <= border <= count <= collect.SAMPLES
            ):
                raise ValueError("completion split mismatch")
            total += count
            last = i
        if (
            info["archive"] != route.archive
            or info["section"] != route.number
            or info["samples"] != total
            or not total
        ):
            raise ValueError("changed supervision identity")
    return {
        kind: mixture.Model(
            kind, {k: np.asarray(v, np.float32) for k, v in values.items()}
        )
        for kind, values in data["models"].items()
    }, digest(raw)


def main():
    import torch

    parser = ArgumentParser(description=__doc__)
    parser.add_argument("root", type=Path)
    parser.add_argument("base", type=Path)
    parser.add_argument("output", type=Path)
    args = parser.parse_args()
    opencv = serial()
    torch.set_num_threads(1)
    torch.set_num_interop_threads(1)
    torch.use_deterministic_algorithms(True)
    _, parent = filter.load(args.base)
    base = parse(args.base.read_bytes())
    if not base.get("training") or not base.get("validation") or base.get("domain"):
        raise ValueError("recorded camera model required")
    source = identity()
    x, training = examples(args.root, "fit")
    v, validation = examples(args.root, "dev")
    params = {}
    traces = {}
    fixed = bank.controls(v[0])
    print(
        "fixed selection",
        {k: float(np.mean(np.abs(value - v[1]))) for k, value in fixed.items()},
        flush=True,
    )
    for method in KINDS:
        model, trace = mixture.fit(method, x, v)
        params[method] = model.export()
        traces[method] = trace
        print(method, min(trace), flush=True)
    if identity() != source:
        raise ValueError("completion sources changed")
    info = dict(
        parent=parent,
        source=source,
        fit=training,
        dev=validation,
        models=params,
        trace=traces,
        columns=list(bank.COLUMNS),
        torch=str(torch.__version__),
        numpy=np.__version__,
        opencv=opencv,
    )
    seal(args.output / "completion.json", canonical(info))
    print("model", load(args.output, parent)[1], flush=True)


if __name__ == "__main__":
    main()
