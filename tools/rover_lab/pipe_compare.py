"""Observe three disconnected POSIX handoffs using a common launch time."""

from __future__ import annotations

import argparse
from contextlib import ExitStack
from pathlib import Path
import platform
import subprocess
import time

from receipt_timing import audit
from rover_replay.records import canonical, digest, natural, parse, seal


CASES = {
    "single50": ("single", 20),
    "staged50": ("staged", 20),
    "staged100": ("staged", 10),
}


def inspect(folder, seconds, fault):
    natural(seconds, 1, 7200)
    if fault not in ("clean", "stall", "drop"):
        raise ValueError("unknown scenario")
    reports = {}
    for name, (mode, period) in CASES.items():
        report = audit((folder / (name + ".txt")).read_bytes())
        h = report["header"]
        if h != dict(
            format="receipt-v1",
            run=f"pipe-{mode}-{fault}",
            epoch=1,
            period_ms=period,
            duration_ms=1000 * seconds,
            first_by_ms=150,
            clock="common",
            rate_ppm=0,
        ):
            raise ValueError("wrong handoff run")
        reports[name] = report
    return reports


def capture(exe, folder, seconds, fault):
    natural(seconds, 1, 7200)
    if fault not in ("clean", "stall", "drop"):
        raise ValueError("unknown scenario")
    exe = exe.resolve(strict=True)
    binary = digest(exe.read_bytes())
    folder.mkdir(parents=True, exist_ok=False)
    workers = []
    with ExitStack() as files:
        # All native processes validate that this origin is still in the future.
        origin = time.monotonic_ns() + 2_000_000_000
        try:
            for name, (mode, period) in CASES.items():
                stream = files.enter_context((folder / (name + ".txt")).open("xb"))
                args = [exe, str(seconds), str(period), mode, fault, str(origin)]
                workers.append(subprocess.Popen(args, stdout=stream))
            for worker in workers:
                if worker.wait(timeout=seconds + 20) != 0:
                    raise RuntimeError("incomplete capture")
        finally:
            for worker in workers:
                if worker.poll() is None:
                    worker.kill()
                worker.wait()
    if digest(exe.read_bytes()) != binary:
        raise RuntimeError("capture binary changed")
    record = dict(
        scope="host-pipe-only",
        seconds=seconds,
        fault=fault,
        binary_sha256=binary,
        origin_ns=origin,
        os=platform.system(),
        machine=platform.machine(),
        reports=inspect(folder, seconds, fault),
    )
    seal(folder / "audit.json", canonical(record) + b"\n")
    return record


def verify(folder):
    record = parse((folder / "audit.json").read_bytes())
    if record["scope"] != "host-pipe-only" or canonical(record["reports"]) != canonical(
        inspect(folder, record["seconds"], record["fault"])
    ):
        raise ValueError("capture review")
    return record


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("folder", type=Path)
    group = parser.add_mutually_exclusive_group(required=True)
    group.add_argument("--exe", type=Path)
    group.add_argument("--verify", action="store_true")
    parser.add_argument("--seconds", type=int, default=30)
    parser.add_argument("--fault", choices=("clean", "drop", "stall"), default="clean")
    args = parser.parse_args()
    record = (
        verify(args.folder)
        if args.verify
        else capture(args.exe, args.folder, args.seconds, args.fault)
    )
    for name in CASES:
        print(name, canonical(record["reports"][name]).decode())


if __name__ == "__main__":
    main()
