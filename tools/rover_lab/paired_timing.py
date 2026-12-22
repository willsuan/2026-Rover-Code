"""Compare three periodic virtual writers under the same four background jobs."""

from __future__ import annotations
from argparse import ArgumentParser, Namespace
from pathlib import Path
import multiprocessing as mp
import platform
import time
import cv2 as cv
import numpy as np
import load_replay as load
from check_load import check_ring
from writer_budget import window
from rover_replay.records import canonical, digest, natural, parse, seal

# All 50 Hz releases coincide. The 100 Hz worker uses those same release
# instants plus a second opportunity midway. No writer has an external sink.
ARMS = (
    ("staged50", "staged", 20),
    ("paced50", "paced", 20),
    ("staged100", "staged", 10),
)


def code():
    return {
        p.name: digest(p.read_bytes()) for p in (Path(__file__), Path(load.__file__))
    }


def compare_intervals(left, right, seconds):
    """Count elapsed writer deadlines per ten-second block on one shared clock."""

    def blocks(data):
        starts = data[:, 1] // load.NS
        next_end = data[1:, 2] // load.NS
        lost = next_end - starts[:-1] >= 40
        buckets = np.minimum(next_end[lost] // 10000, (seconds - 1) // 10)
        return np.bincount(buckets, minlength=(seconds + 9) // 10)

    a, b = blocks(left), blocks(right)
    return dict(
        blocks=len(a),
        reference=int(a.sum()),
        candidate=int(b.sum()),
        reference_only=int(((a > 0) & (b == 0)).sum()),
        candidate_only=int(((a == 0) & (b > 0)).sum()),
        both=int(((a > 0) & (b > 0)).sum()),
        neither=int(((a == 0) & (b == 0)).sum()),
    )


def review(folder, seconds, ring=False, *, variants=ARMS):
    natural(seconds, 2, 7200)
    common = folder / "shared"
    shared = load.review(common, seconds, load.JOBS[1:])
    if ring and check_ring(common) != 16:
        raise ValueError("incomplete_ring")
    arms = {}
    records = {}
    for name, wait, period in variants:
        job = load.Job("lease", period)
        stats = load.review(folder / name, seconds, (job,))["lease"]
        trace = np.load(folder / name / "lease.npy", allow_pickle=False)
        if stats["completed"] != stats["result_sum"]:
            raise ValueError("writer_output")
        records[name] = trace
        scenarios = []
        for us in (0, 2000, 5000):
            r = window(trace, us)
            del r["critical"]
            scenarios.append(r)
        arms[name] = dict(wait=wait, timing=stats, model=scenarios)
    paired = {
        k: compare_intervals(records[variants[0][0]], v, seconds)
        for k, v in records.items()
        if k != variants[0][0]
    }
    return dict(shared=shared, arms=arms, paired=paired)


def execute(out, seconds, models, guard, backend):
    sources = code()
    out.mkdir(parents=True, exist_ok=False)
    groups = [("shared", "paced", load.JOBS[1:])] + [
        (k, w, (load.Job("lease", ms),)) for k, w, ms in ARMS
    ]
    ctx = mp.get_context("spawn")
    ready = ctx.Barrier(1 + sum(len(g[-1]) for g in groups))
    origin = ctx.Value("q", 0)
    started = ctx.Event()
    workers = []
    for name, wait, jobs in groups:
        target = out / name
        target.mkdir()
        settings = Namespace(
            output=target,
            seconds=seconds,
            models=models,
            guard=guard,
            backend=backend,
            wait=wait,
            mode="process",
            schedule="spread",
        )
        for job in jobs:
            workers.append(
                ctx.Process(
                    target=load.worker, args=(job, settings, ready, origin, started)
                )
            )
    for worker in workers:
        worker.start()
    try:
        ready.wait(timeout=90)
        origin.value = time.monotonic_ns() + 500 * load.NS
        started.set()
    finally:
        for worker in workers:
            worker.join(timeout=seconds + 30)
    if any(w.exitcode != 0 for w in workers) or code() != sources:
        raise RuntimeError("workers or recording harness changed")
    report = dict(
        scope="paired-cpu-only",
        seconds=seconds,
        backend=backend,
        shared_phase_ms=load.SPREAD,
        workers=len(workers),
        os=platform.system(),
        machine=platform.machine(),
        opencv=cv.__version__,
        python=platform.python_version(),
        numpy=np.__version__,
        source=sources,
        model=digest((models / "models.json").read_bytes()),
        guard=digest((guard / "surface.json").read_bytes()),
        measured=review(out, seconds, True),
    )
    seal(out / "comparison.json", canonical(report) + b"\n")
    return report


def main():
    p = ArgumentParser(description=__doc__)
    p.add_argument("folder", type=Path)
    p.add_argument("--verify", action="store_true")
    p.add_argument("--ring", action="store_true")
    p.add_argument("--seconds", type=int, default=30)
    p.add_argument("--models", type=Path)
    p.add_argument("--guard", type=Path)
    p.add_argument("--backend", choices=("native", "python"), default="native")
    a = p.parse_args()
    if a.verify:
        result = parse((a.folder / "comparison.json").read_bytes())
        if (
            result["scope"] != "paired-cpu-only"
            or result["workers"] != 7
            or result["shared_phase_ms"] != load.SPREAD
            or result["measured"] != review(a.folder, result["seconds"], a.ring)
        ):
            raise ValueError("comparison mismatch")
    else:
        if not a.models or not a.guard or not 3 <= a.seconds <= 7200:
            p.error("require model directories and 3 to 7200 seconds")
        result = execute(a.folder, a.seconds, a.models, a.guard, a.backend)
    for name, data in result["measured"]["arms"].items():
        s = data["timing"]
        print(
            name,
            s["completed"],
            s["skipped"],
            s["late"],
            round(s["response_ms"]["99"], 3),
            [v["quantized_ge_40_ms"] for v in data["model"]],
        )


if __name__ == "__main__":
    main()
