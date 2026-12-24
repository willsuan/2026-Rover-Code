"""Recompute host-only cadence and exclusive endpoint deadlines from raw times."""

from __future__ import annotations

import argparse
from dataclasses import dataclass
import hashlib
from itertools import groupby
from pathlib import Path

import numpy as np

from rover_replay.records import canonical, digest, natural, seal

MS = 1_000_000
FIRST = 130
MAX = 14400
PHASE = 5 * MS
DT = 10 * MS
MODES = ("forward", "local50", "local100")
CAUSES = ("active_to_end", "expired", "rejected", "veto", "tail")
FAULTS = ("clean", "source", "sensor", "broker", "reader", "stop", "invalid")


@dataclass(frozen=True)
class Capture:
    seconds: int
    fault: str
    published: np.ndarray
    gates: np.ndarray
    receipts: np.ndarray
    devices: dict
    identity: str


def read(path):
    """Read each sorted section into a fixed-width matrix, without Python row lists."""
    fingerprint = hashlib.sha256()
    if path.stat().st_size > 512 * 1024 * 1024:
        raise ValueError("capture size")
    with path.open("rb") as f:

        def lines():
            for line in f:
                if len(line) > 320 or not line.endswith(b"\n") or line[1:2] != b",":
                    raise ValueError("cadence record")
                fingerprint.update(line)
                yield line

        groups = iter(groupby(lines(), key=lambda x: x[:1]))

        def group(tag):
            item = next(groups, None)
            if item is None or item[0] != tag:
                raise ValueError("cadence log order")
            return item[1]

        def matrix(tag, n):
            def records():
                for j, x in enumerate(group(tag)):
                    v = x[2:-1]
                    if (
                        j >= MAX * 100
                        or not v
                        or v.translate(None, b"0123456789,-")
                        or v.count(b",") != n - 1
                    ):
                        raise ValueError("invalid numeric row")
                    yield v

            data = np.loadtxt(
                records(), delimiter=",", comments=None, dtype=np.int64, ndmin=2
            )
            if (
                not len(data)
                or data.shape[1] != n
                or np.any(data < -1)
                or np.any(data > 10**15)
            ):
                raise ValueError("cadence range")
            return data

        def devices(name):
            out = {}
            for j, x in enumerate(group(b"D")):
                tag, key, *rest = x.decode("ascii").strip().split(",")[1:]
                if tag != name or j >= len(MODES) or int(key) != j or len(rest) != 4:
                    raise ValueError("device report")
                out[MODES[j]] = list(map(int, rest))
            if len(out) != len(MODES):
                raise ValueError("missing device outcome")
            return out

        rx = matrix(b"R", 2)
        remote = devices("pipe")
        pub = matrix(b"P", 5)
        gate = matrix(b"G", 11)
        direct = devices("ready")
        trailer = list(group(b"E"))
        if len(trailer) != 1 or next(groups, None):
            raise ValueError("cadence trailer")
        version, s, name, n, m = trailer[0].decode("ascii").strip().split(",")[1:]
        seconds = natural(int(s), 1, MAX)
        if (
            version != "1"
            or name not in FAULTS
            or int(n) != len(pub)
            or int(m) != len(gate)
        ):
            raise ValueError("recorded counts")
        return Capture(
            seconds,
            name,
            pub,
            gate,
            rx,
            dict(ready=direct, pipe=remote),
            fingerprint.hexdigest(),
        )


def order(slot, issued, count, shift):
    scheduled = DT * slot + shift
    if (
        slot[0] < 0
        or slot[-1] >= count
        or (np.diff(slot) <= 0).any()
        or (issued < scheduled).any()
        or (issued >= scheduled + DT).any()
    ):
        raise ValueError("release order")


def source(t):
    p, ts, ready, mask, dropped = t.published.T
    g, begin, issue, done, last, drive, stamp, sensor, shot, veto, lost = t.gates.T
    rx, received = t.receipts.T
    n = t.seconds * 100
    order(p, ts, n, 0)
    order(g, begin, n, PHASE)
    pause = (p >= 30) & (p < 56)
    expected = (p % 5 == 0) & ~(pause & (t.fault == "source"))
    observe = (p % 2 == 0) & ~(pause & (t.fault == "sensor"))
    if (
        not np.array_equal(mask, expected.astype(int) + 2 * observe)
        or (mask == 0).any()
    ):
        raise ValueError("unexpected sample cadence")
    if (
        not np.isin(np.concatenate([veto, lost, dropped]), [0, 1]).all()
        or (ts > ready).any()
        or (ready[:-1] > ts[1:]).any()
        or (np.diff(veto) < 0).any()
        or (begin > issue).any()
        or (issue > done).any()
        or (done[:-1] > begin[1:]).any()
        or (begin >= n * DT).any()
    ):
        raise ValueError("clock or latch")
    if (
        not np.array_equal(g[lost == 0], rx)
        or (received < done[lost == 0]).any()
        or (np.diff(received) < 0).any()
    ):
        raise ValueError("anonymous receipt")
    if (np.diff(last) < 0).any():
        raise ValueError("out-of-order input")
    good = dropped == 0

    def latest(valid):
        pos = np.flatnonzero(good & valid)
        idx = np.searchsorted(p[pos], last, side="right") - 1
        return np.r_[pos, -1][idx]

    def values(row, idx):
        return np.where(idx >= 0, row[idx], -1)

    end = latest(mask > 0)
    if not np.array_equal(last, values(p, end)) or (values(ready, end) > issue).any():
        raise ValueError("causality")
    # Bind retained timestamps after a veto as well. An invalid or expired
    # packet can leave the previous decoded input in the timing record.
    known = np.searchsorted(p, drive).clip(max=len(p) - 1)
    present = drive >= 0
    if (
        (np.diff(drive) < 0).any()
        or (drive > last).any()
        or not (stamp[~present] == -1).all()
        or not np.all(good[known[present]] & expected[known[present]])
        or not np.array_equal(p[known[present]], drive[present])
        or not np.array_equal(ts[known[present]], stamp[present])
    ):
        raise ValueError("source sample identity")
    # A command rejected by a veto is never used to validate a prior grant.
    for valid, key, time, check in (
        (observe, sensor, shot, np.ones_like(sensor, bool)),
        (expected, drive, stamp, veto == 0),
    ):
        ix = latest(valid)
        if not np.array_equal(key[check], values(p, ix)[check]) or not np.array_equal(
            time[check], values(ts, ix)[check]
        ):
            raise ValueError("sample binding")
    both = (drive >= 0) & (sensor >= 0)
    old = issue // MS >= np.minimum(stamp // MS + 150, shot // MS + 100)
    required = both & (old | (issue // MS >= t.seconds * 1000))
    if t.fault in ("stop", "invalid"):
        required |= values(p, latest(expected)) >= 30
    # Decode falls between broker wake and issue. Individual packet decode
    # times within a drained batch are not recorded, so bound both cases.
    sent = np.flatnonzero(good & expected & (p <= last[-1]))
    row = np.searchsorted(last, p[sent])
    cap = np.minimum(ts[sent] // MS + 150, t.seconds * 1000)
    possible = required.copy()
    possible[row[issue[row] // MS >= cap]] = True
    required[row[begin[row] // MS >= cap]] = True
    if veto.any() and not possible[first(veto > 0)]:
        raise ValueError("unexplained veto")
    if (required & (veto == 0)).any():
        raise ValueError("missing veto")
    return dict(
        releases=n,
        issued=len(g),
        missed=n - len(g),
        source=int(expected.sum()),
        coverage=int(observe.sum()),
        source_missing=n // 5 - int(expected.sum()),
        coverage_missing=n // 2 - int(observe.sum()),
        input_drops=int(dropped.sum()),
        handoff_drops=int(lost.sum()),
        last=int(last[-1]),
        first_veto=int(g[veto.astype(bool)][0]) if veto.any() else None,
    )


def distribution(x):
    if not len(x):
        return None
    low, med, p95, p99, tail, hi = np.percentile(x, [0, 50, 95, 99, 99.9, 100])
    return {
        k: float(v) / MS
        for k, v in zip(
            ("min", "median", "p95", "p99", "p999", "max"),
            (low, med, p95, p99, tail, hi),
            strict=True,
        )
    }


def first(mask):
    ids = np.flatnonzero(mask)
    return int(ids[0]) if len(ids) else len(mask)


def intervals(start, end):
    if not len(start):
        return dict(n=0, total_ms=0.0, worst_ms=0.0)
    # The opportunities arrive in order. Sort by intersecting deadline
    # as well so a late current deadline cannot hide an earlier outage.
    idx = np.argsort(start, kind="stable")
    start, end = start[idx], end[idx]
    stopped = np.maximum.accumulate(end)
    breaks = np.r_[0, np.flatnonzero(start[1:] > stopped[:-1]) + 1]
    spans = stopped[np.r_[breaks[1:] - 1, len(end) - 1]] - start[breaks]
    return dict(
        n=len(breaks),
        total_ms=float(spans.sum()) / MS,
        worst_ms=float(spans.max()) / MS,
    )


def plan(gates, times, seconds, mode):
    g, start, issued, ready, _, drive, generated, sensor, acquired, veto, _ = gates.T
    ids = np.flatnonzero((drive >= 0) & (sensor >= 0))
    if mode == "forward":
        ids = ids[np.diff(drive[ids], prepend=-1) != 0]
    elif mode == "local50":
        ids = ids[g[ids] % 2 == 0]
    elif mode != "local100":
        raise ValueError("cadence arm")
    end = seconds * 1000
    issue = issued[ids]
    times = times[ids]
    slots = g[ids]
    goal = np.minimum(
        np.minimum(generated[ids] // MS + 150, acquired[ids] // MS + 100),
        np.minimum(issue // MS + 40, end),
    )
    before = np.r_[FIRST, goal][:-1]
    deadline = np.minimum(goal, before) * MS
    miss = times >= deadline
    same = np.diff(issue // MS, prepend=-1) <= 0
    fault = first(miss | same)
    hold = first(veto > 0)
    lost = len(ids)
    reason = 0
    trigger = -1
    if hold < len(g) and (fault == len(ids) or hold <= ids[fault]):
        lost = int(np.searchsorted(ids, hold))
        reason = 3
        trigger = int(g[hold])
    elif fault < len(ids):
        lost = fault
        reason = 1 if times[fault] >= before[fault] * MS else 2
        trigger = int(slots[fault])
    expiry = int(goal[lost - 1]) if lost else FIRST
    if not reason and expiry < end:
        reason = 4
    result = [lost, trigger, expiry, reason]
    # Following a loss, no later row is a successful renewal. These
    # pairwise timing diagnostics continue to help locate bottlenecks.
    late = miss & (start[ids] >= deadline)
    drain = miss & ~late & (issue >= deadline)
    work = miss & ~late & ~drain & (ready[ids] >= deadline)
    pipe = miss & ~late & ~drain & ~work
    duration = times - deadline
    counts = dict(
        n=len(ids),
        miss=int(miss.sum()),
        same_tick=int(same.sum()),
        late_wake=int(late.sum()),
        drain=int(drain.sum()),
        work=int(work.sum()),
        handoff=int(pipe.sum()),
        own_expired=int((times >= goal * MS).sum()),
        late_ms=distribution(duration[miss]),
        gap_ms=distribution(np.diff(times)),
        budget_ms=distribution(-duration),
        intervals=intervals(deadline[miss], times[miss]),
    )
    return result, dict(
        accepted=lost,
        slot=trigger,
        last_expiry_ms=expiry,
        reason=CAUSES[reason],
        diagnostic=counts,
    )


def audit(t):
    stats = source(t)
    done = t.gates[:, 3]
    _, rx = t.receipts.T
    delivered = t.gates[t.gates[:, -1] == 0]
    g = t.gates
    distributions = dict(
        release=distribution(g[:, 1] - PHASE - g[:, 0] * DT),
        input_drain=distribution(g[:, 2] - g[:, 1]),
        assessment=distribution(g[:, 3] - g[:, 2]),
        handoff=distribution(rx - delivered[:, 3]),
        source_age=distribution((rx - delivered[:, 6])[delivered[:, 5] >= 0]),
        coverage_age=distribution((rx - delivered[:, 8])[delivered[:, 7] >= 0]),
    )
    results = {}
    for name, frames, time in (("ready", t.gates, done), ("pipe", delivered, rx)):
        details = {}
        for mode in MODES:
            computed, details[mode] = plan(frames, time, t.seconds, mode)
            if t.devices[name][mode] != computed:
                raise ValueError("independent endpoint mismatch " + name + " " + mode)
        results[name] = details
    return dict(
        format="cadence-review-1",
        scope="anonymous-host-pipes",
        seconds=t.seconds,
        fault=t.fault,
        capture=t.identity,
        code=digest(Path(__file__).read_bytes()),
        stats=stats,
        latency_ms=distributions,
        **results,
    )


def run(path, out, *, verify=False):
    report = canonical(audit(read(path))) + b"\n"
    if verify:
        if out.read_bytes() != report:
            raise ValueError("cadence report changed")
    else:
        seal(out, report)
    return digest(report)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("path", type=Path)
    p.add_argument("out", type=Path)
    p.add_argument("--verify", action="store_true")
    print(run(**vars(p.parse_args())))
