"""Measure matched host timers without priority changes, actuators or a ROS graph."""

from __future__ import annotations

import argparse
import io
import multiprocessing as mp
from pathlib import Path
import platform
import resource
import sys
import time

import cv2 as cv
import numpy as np

from rover_replay.guard import Report, VirtualSink, _Write
from rover_replay.records import canonical, digest, parse, seal
from rover_replay.wire import Contract, Frame, Kind, Source

import load_replay as load
from paired_timing import review

VARIANTS = (
    ("python50", "staged", 20),
    ("native50", "staged", 20),
    ("native100", "staged", 10),
)


def trial(slot):
    # Same semantic workload as pulse.cpp. No plant or task control.
    session = slot + 1
    request = slot % 1601 - 800
    grant = Contract(session, 1, 1, Source.NAV, 100, 500, 0, 1, 0, 600)
    peer = Frame.decode(
        Frame(Kind.ACK, session, 1, 1, 1, 115, 150, Source.NAV).encode()
    )
    intent = Frame.decode(
        Frame(Kind.DRIVE, session, 1, 1, 2, 135, 150, Source.NAV, request).encode()
    )
    if peer.kind != Kind.ACK or intent.kind != Kind.DRIVE:
        return False
    first = grant.deadline(peer, 120, 0, after=0)
    source = grant.deadline(intent, 140, 1, after=120)
    sink = VirtualSink()
    sink.arm(120, 1, closes=500, first_by=first)
    r = sink.apply(
        140,
        _Write(
            Report(
                intent.generation,
                intent.sequence,
                intent.mm_s,
                intent.mrad_s,
                min(180, source),
                "eligible",
            ),
            source,
            140,
        ),
    )
    return (
        r.eligible
        and r.mm_s == request
        and r.expires == 180
        and sink.read(180).reason == "device_expired"
    )


def collect(start, period_ms, count):
    trace = np.empty((count, 4), dtype=np.int64)
    period = period_ms * load.NS
    slot = n = 0
    while slot < count:
        due = start + slot * period
        now = time.monotonic_ns()
        while now < due:
            time.sleep(load.sleep_interval((due - now) / 1e9, "staged"))
            now = time.monotonic_ns()
        slot = max(slot, (now - start) // period)
        if slot >= count:
            break
        ok = trial(slot)
        end = time.monotonic_ns()
        trace[n] = (slot, now - start, end - start, ok)
        n += 1
        slot += 1
    return trace[:n].copy()


def check_clock(clock):
    widths = []
    for _ in range(32):
        a = time.monotonic_ns()
        other = clock()
        b = time.monotonic_ns()
        if not a <= other <= b:
            raise ValueError("timebases differ")
        widths.append(b - a)
    if min(widths) > 50000:
        raise ValueError("clock comparison uncertainty")
    return min(widths)


def writer(name, period, folder, seconds, ready, origin, started):
    try:
        before = time.monotonic_ns()
        if name.startswith("native"):
            import _rover_pulse as pulse

            check_clock(pulse.monotonic_ns)
            loop = pulse.collect
        else:
            loop = collect
        job = load.Job("lease", period)
        if not all(trial(i) for i in range(8)):
            raise ValueError("fixture")
        loop(time.monotonic_ns(), period, 3)
        init = (time.monotonic_ns() - before) * 1e-9
        ready.wait(timeout=90)
        if not started.wait(timeout=10):
            raise TimeoutError("barrier")
        start = origin.value
        cpu = time.process_time()
        trace = loop(start, period, load.ticks(job, seconds))
        cpu = time.process_time() - cpu
        if name.startswith("native"):
            check_clock(pulse.monotonic_ns)
        stats = load.stats(job, seconds, trace)
        buf = io.BytesIO()
        np.save(buf, trace, allow_pickle=False)
        seal(folder / "lease.npy", buf.getvalue())
        peak = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss
        stats.update(
            trace_sha256=digest(buf.getvalue()),
            cpu_s=cpu,
            init_and_warmup_s=init,
            peak_rss_mib=peak / (1024**2 if sys.platform == "darwin" else 1024),
        )
        seal(folder / "lease.json", canonical(stats) + b"\n")
    except BaseException:
        ready.abort()
        raise


def source_hashes():
    lab = Path(__file__).resolve().parent
    root = lab.parents[1]
    lease = root / "tools/lease_v3"
    replay = root / "ros2_ws/src/rover_replay/rover_replay"
    files = (
        [
            lab / name
            for name in (
                "native_timing.py",
                "load_replay.py",
                "paired_timing.py",
                "writer_budget.py",
            )
        ]
        + [
            lease / name
            for name in (
                "pulse.cpp",
                "include/lease_v3.hpp",
                "include/device.hpp",
                "include/trial.hpp",
            )
        ]
        + [replay / name for name in ("guard.py", "wire.py")]
    )
    return {str(p.relative_to(root)): digest(p.read_bytes()) for p in files}


def run(out, seconds, models, guard, backend):
    import _rover_pulse as pulse

    check_clock(pulse.monotonic_ns)
    code = source_hashes()
    out.mkdir(parents=True, exist_ok=False)
    ctx = mp.get_context("spawn")
    ready = ctx.Barrier(len(VARIANTS) + len(load.JOBS))
    origin = ctx.Value("q", 0)
    started = ctx.Event()
    workers = []
    for name, _, ms in VARIANTS:
        (out / name).mkdir()
        workers.append(
            ctx.Process(
                target=writer,
                args=(name, ms, out / name, seconds, ready, origin, started),
            )
        )
    (out / "shared").mkdir()
    settings = argparse.Namespace(
        output=out / "shared",
        seconds=seconds,
        models=models,
        guard=guard,
        backend=backend,
        wait="paced",
        mode="process",
        schedule="spread",
    )
    for job in load.JOBS[1:]:
        workers.append(
            ctx.Process(
                target=load.worker, args=(job, settings, ready, origin, started)
            )
        )
    for w in workers:
        w.start()
    try:
        ready.wait(timeout=90)
        origin.value = time.monotonic_ns() + 500 * load.NS
        started.set()
    finally:
        for w in workers:
            w.join(timeout=seconds + 30)
    if any(w.exitcode != 0 for w in workers) or source_hashes() != code:
        raise RuntimeError("worker or harness mismatch")
    result = dict(
        scope="native-timing-cpu-only",
        seconds=seconds,
        os=platform.system(),
        machine=platform.machine(),
        python=platform.python_version(),
        opencv=cv.__version__,
        numpy=np.__version__,
        backend=backend,
        shared_phase_ms=load.SPREAD,
        workers=len(workers),
        source=code,
        binary=digest(Path(pulse.__file__).read_bytes()),
        model=digest((models / "models.json").read_bytes()),
        guard=digest((guard / "surface.json").read_bytes()),
        measured=review(out, seconds, True, variants=VARIANTS),
    )
    seal(out / "comparison.json", canonical(result) + b"\n")
    return result


def verify(out, ring=False):
    result = parse((out / "comparison.json").read_bytes())
    if (
        result["scope"] != "native-timing-cpu-only"
        or result["workers"] != 7
        or result["shared_phase_ms"] != load.SPREAD
        or result["measured"] != review(out, result["seconds"], ring, variants=VARIANTS)
    ):
        raise ValueError("timing receipt")
    return result


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("folder", type=Path)
    p.add_argument("--verify", action="store_true")
    p.add_argument("--ring", action="store_true")
    p.add_argument("--seconds", type=int, default=30)
    p.add_argument("--models", type=Path)
    p.add_argument("--guard", type=Path)
    p.add_argument("--backend", choices=("native", "python"), default="native")
    a = p.parse_args()
    if a.verify:
        result = verify(a.folder, a.ring)
    else:
        if not 3 <= a.seconds <= 7200 or not a.models or not a.guard:
            p.error("3 to 7200 seconds and two model directories required")
        result = run(a.folder, a.seconds, a.models, a.guard, a.backend)
    for name, data in result["measured"]["arms"].items():
        s = data["timing"]
        print(
            name,
            s["completed"],
            s["skipped"],
            s["late"],
            round(s["work_ms"]["99"] * 1000, 2),
            round(s["response_ms"]["99"], 3),
            [v["quantized_ge_40_ms"] for v in data["model"]],
        )


if __name__ == "__main__":
    main()
