"""Measure fresh processes against one fixed navigation fixture in install space."""

import argparse
import subprocess
import time
from pathlib import Path
from tempfile import TemporaryDirectory

from ament_index_python.packages import get_package_prefix
import numpy as np

from rover_replay.records import canonical, digest, parse, seal, natural


def run(attempts):
    natural(attempts, 1, 100)
    executable = (
        Path(get_package_prefix("rover_replay"))
        / "lib"
        / "rover_replay"
        / "rover_replay"
    )
    if not executable.is_file():
        raise ValueError("missing installed executable")
    fingerprint = None
    durations = []
    with TemporaryDirectory() as tmp:
        for i in range(attempts):
            path = Path(tmp) / (str(i) + ".json")
            start = time.monotonic_ns()
            result = subprocess.run(
                [str(executable), "nav-check", "--starts", "1", "--output", str(path)],
                cwd=tmp,
                timeout=90,
                check=True,
                capture_output=True,
            )
            durations.append((time.monotonic_ns() - start) * 1e-6)
            summary = parse(result.stdout)
            raw = path.read_bytes()
            report = parse(raw)
            if (
                summary != {k: v for k, v in report.items() if k != "cases"}
                or summary["middleware"]
                or summary["physical"]
                or summary["clean_cancels"] != 1
                or report["cases"][0]["reason"] != "canceled"
                or report["cases"][-1]["reason"] != "staged"
            ):
                raise ValueError("unexpected process result")
            fingerprint = fingerprint or digest(raw)
            if digest(raw) != fingerprint:
                raise ValueError("fresh process disagreement")
    return dict(
        scope="offline-process",
        fresh_processes=attempts,
        exercise=summary,
        digest=fingerprint,
        elapsed_ms=durations,
        median_ms=float(np.median(durations)),
        p95_ms=float(np.percentile(durations, 95)),
    )


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--attempts", type=int, default=20)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    report = run(args.attempts)
    seal(args.output, canonical(report) + b"\n")
    print(canonical(report).decode())


if __name__ == "__main__":
    main()
