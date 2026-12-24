"""Would the measured host update times bridge a 40 ms virtual writer timeout?"""

from __future__ import annotations

import argparse
from pathlib import Path

import numpy as np
from rover_replay.guard import Report, VirtualSink, _Write
from rover_replay.records import canonical, digest, seal

from check_load import check
from load_replay import NS

LIMIT_MS = 40


def window(trace, delay_us=0):
    """No transport in the original CPU trial. Model one in-order write after each job.

    Generation is fixed throughout. First expiry latches. All later opportunities
    are diagnostics and never count as resumed output. The analytical intervals
    use exact nanoseconds. Replay uses the sink's integer millisecond clock,
    quantizing issued and arrival down on the same local timebase.
    """
    if type(delay_us) is not int or not 0 <= delay_us <= 20000:
        raise ValueError("delay")
    if (
        not isinstance(trace, np.ndarray)
        or trace.ndim != 2
        or trace.shape[1] != 4
        or trace.dtype != np.int64
        or len(trace) < 2
    ):
        raise ValueError("lease_trace")
    slots, starts, ends, ok = trace.T
    if (
        np.any(trace < 0)
        or np.max(ends) > 10**15
        or np.any(ok != 1)
        or np.any(starts > ends)
        or np.any(starts[1:] < ends[:-1])
        or np.any(slots[1:] <= slots[:-1])
        or np.max(slots) > 10**8
    ):
        raise ValueError("lease_intervals")
    arrivals = ends + delay_us * 1000
    gaps = arrivals[1:] - starts[:-1]
    ticks = arrivals[1:] // NS - starts[:-1] // NS
    exact = np.flatnonzero(gaps >= LIMIT_MS * NS)
    clipped = np.flatnonzero(ticks >= LIMIT_MS)
    # Compare the numerical calculation to the real offline sink policy.
    # The invented source deadline always exceeds its writer deadline.
    sink = VirtualSink()
    sink.arm(0, 1)
    first = None
    accepted = 0
    for slot, start, arrival in zip(slots, starts // NS, arrivals // NS):
        issue = int(start)
        output = sink.apply(
            int(arrival),
            _Write(
                Report(1, int(slot) + 1, 100, 0, issue + LIMIT_MS, "eligible"),
                issue + 150,
                issue,
            ),
        )
        if not output.eligible:
            first = int(slot)
            break
        accepted += 1
    # arm(0, 1) has a separate exclusive 150 ms initial deadline.
    # A delayed first release can miss it without any inter-write gap.
    eps = [0] if arrivals[0] // NS >= 150 else []
    if clipped.size:
        eps.append(int(clipped[0]) + 1)
    late = np.flatnonzero(arrivals // NS - starts // NS >= LIMIT_MS)
    if late.size:
        eps.append(int(late[0]))
    repeated = np.flatnonzero(starts[1:] // NS <= starts[:-1] // NS)
    if repeated.size:
        eps.append(int(repeated[0]) + 1)
    if first != (int(slots[min(eps)]) if eps else None):
        raise ValueError("sink_disagreement")
    if first is not None:
        # Challenge the latch with a fresh-looking sample of the same grant.
        after = int(arrivals[-1] // NS) + 1
        token = Report(1, int(slots[-1]) + 2, 100, 0, after + LIMIT_MS, "eligible")
        if sink.apply(after, _Write(token, after + 150, after)).eligible:
            raise ValueError("resume_after_trip")
    return dict(
        delay_us=delay_us,
        updates=len(trace),
        pairs=len(gaps),
        admitted_before_inhibit=accepted,
        first_rejected_slot=first,
        gaps_ge_40_ms=len(exact),
        quantized_ge_40_ms=len(clipped),
        duplicate_issue_ms=len(repeated),
        expired_on_arrival=len(late),
        max_elapsed_ms=float(max(gaps)) / NS,
        elapsed_p99_ms=float(np.percentile(gaps, 99)) / NS,
        critical=[
            dict(
                previous=int(slots[i]),
                next=int(slots[i + 1]),
                elapsed_ms=float(gaps[i]) / NS,
                clock_ms=int(ticks[i]),
            )
            for i in np.union1d(exact, clipped)
        ],
    )


def evaluate(folder):
    reviewed = check(folder)
    source = folder / "lease.npy"
    data = np.load(source, allow_pickle=False)
    return dict(
        scope="offline-host-timeout-model",
        writer_timeout_ms=LIMIT_MS,
        lease_sha256=digest(source.read_bytes()),
        seconds=reviewed["seconds"],
        initial_wait_ms=float(data[0, 1]) / NS,
        final_silence_ms=max(
            0.0, reviewed["seconds"] * 1000.0 - float(data[-1, 1]) / NS
        ),
        timing_clean=reviewed["timing_clean"],
        hardware_evidence=False,
        cases=[window(data, d) for d in (0, 2000, 5000, 10000)],
    )


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("folder", type=Path)
    p.add_argument("--output", type=Path)
    a = p.parse_args()
    report = evaluate(a.folder)
    if a.output:
        seal(a.output, canonical(report) + b"\n")
    for case in report["cases"]:
        del case["critical"]
    print(canonical(report).decode())


if __name__ == "__main__":
    main()
