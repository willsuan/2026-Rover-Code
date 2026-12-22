"""Paced offline CPU and storage exercise. No interfaces to the rover or radio.

Each independent worker consumes virtual input. No result is an instruction
to an actuator. Record scheduling delay separately from processing time.
"""

from __future__ import annotations
import argparse
from dataclasses import dataclass
import io
import json
import math
import multiprocessing as mp
import os
from pathlib import Path
import platform
import resource
import sys
import threading
import time

import cv2 as cv
import numpy as np

from rover_replay.records import canonical, digest, seal


@dataclass(frozen=True)
class Job:
    name: str
    period_ms: int


JOBS = (
    Job("lease", 20),
    Job("post", 50),
    Job("record", 100),
    Job("plan", 200),
    Job("grip", 250),
)
NS = 1000000
# Offsets are smaller than their periods. They do not change slot counts.
SPREAD = {"lease": 0, "post": 3, "record": 7, "plan": 17, "grip": 5}


def phase(job, schedule):
    if schedule == "aligned":
        return 0
    if schedule != "spread":
        raise ValueError("unknown schedule")
    return SPREAD[job.name]


def ticks(job, seconds):
    return (seconds * 1000 + job.period_ms - 1) // job.period_ms


def frame_bank():
    from rover_replay.camera import Post, Rig, render
    from rover_replay.clock import Stamp
    from rover_replay.geometry import Pose

    rng = np.random.default_rng(71022)
    rig = Rig()
    frames = []
    for i in range(16):
        pose = Pose(-1.88 - i * 0.064, -0.045 + i * 0.004, 0.0)
        post = Post(0.0, 0.0, 0.89, math.pi + (i - 8) * 0.077, 1)
        frames.append(
            render(
                rig,
                pose,
                (post,),
                Stamp(1, 20),
                i + 1,
                rng,
                brightness=0.65 + i * 0.022,
            )
        )
    return rig, frames


def workload(name, folder, models, guard, backend):
    if name == "lease":
        from rover_replay.clock import Stamp
        from rover_replay.guard import Coverage, Gate
        from rover_replay.records import Profile
        from rover_replay.wire import Contract, Kind, Source, Frame
        from rover_replay.drive import Plant
        from rover_replay.geometry import Pose

        profile = Profile.read()
        plant = Plant(Pose(0.0, 0.0, 0.0))

        def lease(i):
            # Replay independent grants, rejections and expiry against a model.
            gate = Gate(profile, 1)
            g = Contract(i + 1, 1, 1, Source.NAV, 100, 500, 0, 1, 0, 600)
            gate.authorize(100, g, "bench")
            ack = Frame(Kind.ACK, i + 1, 1, 1, 1, 115, 150, Source.NAV)
            if gate.receive(120, ack.encode()) != "await_input":
                raise ValueError("ack")
            frame = Frame(Kind.DRIVE, i + 1, 1, 1, 2, 135, 150, Source.NAV, 300, 0)
            if gate.receive(140, frame.encode()) != "pending":
                raise ValueError("command")
            x = Coverage(Stamp(1, 134, 1), 2.0, 2.0, 2.0, 0.3, 0.0)
            r = gate.decide(140, "bench", x, permit=True)
            if not r.eligible or gate.sink.read(280).eligible:
                raise ValueError("expiry")
            plant.step(0.3, 0.3, enabled=True)
            return 1

        return lease, None
    if name == "post":
        from perception.post_observation import Rejected
        from perception.post_prism import observe_prism

        rig, frames = frame_bank()

        def post(i):
            x = frames[i % len(frames)]
            try:
                p = observe_prism(x.gray, x.depth, rig.camera, 1, 0.15, 0.20)
            except Rejected:
                return 0
            return int(p.optical_m[2] > 0.0)

        return post, None
    if name == "record":
        _, frames = frame_bank()
        store = (folder / "preview.bin").open("xb")

        def record(i):
            x = frames[i % len(frames)]
            # Finite diagnostic ring. One page per frame, flushed once per second.
            ok, buf = cv.imencode(".jpg", x.gray, [cv.IMWRITE_JPEG_QUALITY, 78])
            if not ok:
                raise ValueError("jpeg")
            values = np.nan_to_num(x.depth, nan=0.0, posinf=0.0, neginf=0.0)
            ok, depth = cv.imencode(
                ".png", np.rint(np.clip(values * 1000, 0, 65535)).astype(np.uint16)
            )
            raw = buf.tobytes() + depth.tobytes()
            if not ok or len(raw) + 16 > 1024 * 1024:
                raise ValueError("preview_page")
            store.seek(i % 16 * 1024 * 1024)
            store.write(
                i.to_bytes(8, "big")
                + len(buf).to_bytes(4, "big")
                + len(depth).to_bytes(4, "big")
                + raw
            )
            if i % 10 == 0:
                store.flush()
                os.fsync(store.fileno())
            return len(raw)

        return record, store
    if name == "plan":
        from rover_replay.planning import Terrain

        y, x = np.indices((129, 129))
        z = 1.2 * np.sin(x / 13) + 1.2 * np.cos(y / 16)
        blocked = (x > 57) & (x < 68) & (y > 31) & (y < 97)
        terrain = Terrain(z, blocked, 1.0, (0.0, 0.0), 1.0)

        def plan(i):
            goal = (117.0, float(99 + i % 17))
            return terrain.solve((7.0, 16.0), goal, backend=backend).expanded

        return plan, None
    if name == "grip":
        from grip_depth.scene import make, calibration
        from grip_depth.proposal import propose
        from grip_depth.center import recenter
        from grip_depth.shadow import OfflineEnsemble
        from grip_depth.surface import Surface

        net = OfflineEnsemble(models)
        veto = Surface(guard)
        frames = [
            (make(i, "pick", "clear")[0], calibration(i, "clear"))
            for i in range(73480, 73496)
        ]

        def infer(i):
            view, rig = frames[i % len(frames)]
            p = propose(view)
            if p.pixel is None:
                return 0
            _, score = net.infer(p.patch)
            point = recenter(view, p)
            if point.pixel is None:
                return 0
            ok = veto.inspect(view, rig, point.pixel)
            return int(
                ok
                and score + 18 * (p.score - 0.75) >= net.thresholds["strict"]["joint"]
            )

        return infer, None
    raise ValueError("unknown task")


def stats(job, seconds, trace):
    n = ticks(job, seconds)
    if (
        trace.ndim != 2
        or trace.shape[1] != 4
        or trace.dtype != np.int64
        or not 0 < len(trace) <= n
    ):
        raise ValueError("timing_trace")
    slot, start, end, result = trace.T
    due = slot * job.period_ms * NS
    if (
        slot[0] < 0
        or slot[-1] >= n
        or np.any(np.diff(slot) <= 0)
        or np.any(start < due)
        or np.any(end < start)
        or np.any(start[1:] < end[:-1])
        or np.any(result < 0)
    ):
        raise ValueError("timing_sequence")

    def describe(values):
        return {
            str(key): float(x / NS)
            for key, x in zip(
                (50, 95, 99, 100), np.percentile(values, [50, 95, 99, 100])
            )
        }

    return dict(
        period_ms=job.period_ms,
        scheduled=n,
        completed=len(slot),
        skipped=n - len(slot),
        late=int(np.sum(end > due + job.period_ms * NS)),
        work_ms=describe(end - start),
        dispatch_ms=describe(start - due),
        response_ms=describe(end - due),
        result_sum=int(sum(result)),
    )


def sleep_interval(remaining, mode):
    """Leave room for coalescing without busy-spinning or changing OS priority."""
    if mode == "direct":
        return remaining
    if mode == "paced":
        if remaining > 0.035:
            return remaining - 0.018
        if remaining > 0.0007:
            return min(0.004, remaining * 0.53)
        return min(0.00023, remaining)
    if mode == "control":
        if remaining > 0.035:
            return remaining - 0.018
        if remaining > 0.00065:
            return 0.42 * remaining
        return min(0.00025, remaining)
    if remaining > 0.035:
        return remaining - 0.018
    if remaining > 0.0012:
        return 0.60 * remaining
    return min(remaining, 0.00048)


def worker(job, args, barrier, begin, started):
    cv.setNumThreads(1)
    close = None
    try:
        before = time.monotonic_ns()
        process, close = workload(
            job.name, args.output, args.models, args.guard, args.backend
        )
        for i in range(4):
            process(i)
        init_s = (time.monotonic_ns() - before) * 1.0e-9
        n = ticks(job, args.seconds)
        trace = np.zeros((n, 4), np.int64)
        barrier.wait(timeout=90)
        if not started.wait(10):
            raise TimeoutError("synchronization")
        t0 = begin.value + phase(job, args.schedule) * NS
        period = job.period_ms * NS
        slot = count = 0
        process_clock = (
            time.process_time if args.mode == "process" else time.thread_time
        )
        cpu = process_clock()
        next_check = 60
        with (args.output / (job.name + ".progress.jsonl")).open("xb") as updates:
            while slot < n:
                due = t0 + slot * period
                now = time.monotonic_ns()
                while now < due:
                    wait = (
                        "direct"
                        if args.wait == "control" and job.name != "lease"
                        else args.wait
                    )
                    time.sleep(sleep_interval((due - now) / 1.0e9, wait))
                    now = time.monotonic_ns()
                # Do not send catch-up bursts. Mark all superseded slots.
                slot = max(slot, (now - t0) // period)
                if slot >= n:
                    break
                result = process(slot)
                end = time.monotonic_ns()
                trace[count] = (slot, now - t0, end - t0, result)
                count += 1
                slot += 1
                if end - t0 >= next_check * 10**9:
                    updates.write(
                        canonical(
                            dict(
                                elapsed_s=next_check,
                                completed=count,
                                skipped=slot - count,
                                cpu_s=process_clock() - cpu,
                                peak_rss=resource.getrusage(
                                    resource.RUSAGE_SELF
                                ).ru_maxrss,
                            )
                        )
                        + b"\n"
                    )
                    updates.flush()
                    next_check += 60
        cpu = process_clock() - cpu
        rows = trace[:count]
        results = stats(job, args.seconds, rows)
        buf = io.BytesIO()
        np.save(buf, rows, allow_pickle=False)
        seal(args.output / (job.name + ".npy"), buf.getvalue())
        peak = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss
        rss = peak / (1024**2 if sys.platform == "darwin" else 1024.0)
        seal(
            args.output / (job.name + ".json"),
            canonical(
                dict(
                    **results,
                    trace_sha256=digest(buf.getvalue()),
                    init_and_warmup_s=init_s,
                    cpu_s=cpu,
                    peak_rss_mib=rss,
                )
            ),
        )
    except BaseException:
        barrier.abort()
        raise
    finally:
        if close:
            close.close()


def review(folder, seconds, jobs):
    summary = {}
    for job in jobs:
        data = (folder / (job.name + ".npy")).read_bytes()
        reported = json.loads((folder / (job.name + ".json")).read_bytes())
        measured = stats(job, seconds, np.load(io.BytesIO(data), allow_pickle=False))
        if digest(data) != reported["trace_sha256"] or any(
            reported[k] != value for k, value in measured.items()
        ):
            raise ValueError("inconsistent_timing_summary")
        summary[job.name] = reported
    return summary


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--seconds", type=int, default=30)
    p.add_argument("--mode", choices=("process", "thread"), default="process")
    p.add_argument("--backend", choices=("python", "native", "auto"), default="auto")
    p.add_argument(
        "--wait", choices=("direct", "staged", "control", "paced"), default="staged"
    )
    p.add_argument("--schedule", choices=("aligned", "spread"), default="aligned")
    p.add_argument("--models", type=Path)
    p.add_argument("--guard", type=Path)
    p.add_argument("--output", type=Path, required=True)
    args = p.parse_args()
    if not 1 <= args.seconds <= 7200 or bool(args.models) != bool(args.guard):
        p.error("duration out of range or weights incomplete")
    args.output.mkdir(parents=True, exist_ok=False)
    jobs = JOBS if args.models else JOBS[:-1]
    worker_code = digest(Path(__file__).read_bytes())
    ctx = mp.get_context("spawn")
    if args.mode == "process":
        factory = ctx.Process
        barrier = ctx.Barrier(len(jobs) + 1)
        begin = ctx.Value("q", 0)
        started = ctx.Event()
    else:
        from types import SimpleNamespace

        factory = threading.Thread
        barrier = threading.Barrier(len(jobs) + 1)
        begin = SimpleNamespace(value=0)
        started = threading.Event()
    workers = [
        factory(target=worker, args=(j, args, barrier, begin, started)) for j in jobs
    ]
    for w in workers:
        w.start()
    try:
        barrier.wait(timeout=90)
        begin.value = time.monotonic_ns() + 500 * NS
        started.set()
    finally:
        for w in workers:
            w.join(timeout=args.seconds + 30)
    if any(w.is_alive() or getattr(w, "exitcode", 0) != 0 for w in workers):
        raise RuntimeError("worker failure")
    if digest(Path(__file__).read_bytes()) != worker_code:
        raise RuntimeError("worker changed during run")
    summary = review(args.output, args.seconds, jobs)
    recap = dict(
        scope="paced-cpu-fixture",
        seconds=args.seconds,
        mode=args.mode,
        wait=args.wait,
        backend=args.backend,
        os=platform.system(),
        machine=platform.machine(),
        python=platform.python_version(),
        opencv=cv.__version__,
        numpy=np.__version__,
        inspector=digest((args.models / "models.json").read_bytes())
        if args.models
        else None,
        pixel_guard=digest((args.guard / "surface.json").read_bytes())
        if args.guard
        else None,
        worker_code=worker_code,
        schedule=args.schedule,
        phase_ms={j.name: phase(j, args.schedule) for j in jobs},
        timing="monotonic_ns",
        gpu=None,
        power=None,
        thermal=None,
        jobs=summary,
    )
    seal(args.output / "summary.json", canonical(recap) + b"\n")
    for job, x in summary.items():
        print(
            job,
            x["completed"],
            x["skipped"],
            x["late"],
            round(x["response_ms"]["99"], 3),
            x["result_sum"],
        )


if __name__ == "__main__":
    main()
