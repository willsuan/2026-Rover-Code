"""Unique associations in measured time. Never match by callback order."""

from __future__ import annotations

from bisect import bisect_left, bisect_right
from collections import Counter
from dataclasses import asdict, dataclass

from .profile import MS
from .scan import quantiles


def around(times, t, bound):
    return range(bisect_left(times, t - bound), bisect_right(times, t + bound))


@dataclass(frozen=True)
class Pair:
    left_ns: int
    right_ns: int
    ready_ns: int
    left: int
    right: int
    left_info: int
    right_info: int


def pair(run):
    events = run.events
    left, right = events["left"], events["right"]
    lt = [e.time for e in left]
    rt = [e.time for e in right]
    li = {e.time: i for i, e in enumerate(events["left_info"])}
    ri = {e.time: i for i, e in enumerate(events["right_info"])}
    uncertainty = run.p.camera.bound_ns
    budget = 2 * MS - uncertainty
    causes = Counter()
    pairs = []
    for a, t in enumerate(lt):
        candidates = around(rt, t, budget)
        if not candidates:
            causes["no_right_in_time"] += 1
            continue
        if len(candidates) != 1 or len(around(lt, rt[candidates[0]], budget)) != 1:
            causes["ambiguous"] += 1
            continue
        b = candidates[0]
        u = rt[b]
        if t not in li or u not in ri:
            causes["no_stamped_calibration"] += 1
            continue
        ready = max(
            left[a].ready,
            right[b].ready,
            events["left_info"][li[t]].ready,
            events["right_info"][ri[u]].ready,
        )
        if ready - min(t, u) + uncertainty >= 200 * MS:
            causes["expired"] += 1
            continue
        pairs.append(Pair(t, u, ready, a, b, li[t], ri[u]))
    result = dict(
        accepted=len(pairs),
        left_rejections=dict(causes),
        unused={k: len(v) - len(pairs) for k, v in events.items() if k != "imu"},
        skew_ns=quantiles([abs(x.left_ns - x.right_ns) for x in pairs]),
        age_ns=quantiles([x.ready_ns - min(x.left_ns, x.right_ns) for x in pairs]),
        candidates=[asdict(x) for x in pairs],
    )
    return pairs, result


def choose(pairs, times, p, packet, gyro):
    """Check both exposures against the same acquired opportunity."""
    if gyro is None:
        return None, "missing_gyro"
    ref = packet.taken.ms * MS
    uncertainty = (
        max(gyro["taken"]["error_ms"], packet.taken.error_ms) * MS + p.camera.bound_ns
    )
    gate = 2 * MS - uncertainty
    if gate < 0:
        return None, "clock_budget"
    candidates = [
        i for i in around(times, ref, gate) if abs(pairs[i].right_ns - ref) <= gate
    ]
    if not candidates:
        return None, "no_pair_in_time"
    if len(candidates) > 1:
        return None, "ambiguous"
    i = candidates[0]
    if pairs[i].ready_ns - ref + uncertainty >= 100 * MS:
        return None, "expired"
    return i, "selected"
