"""Measure paired passive observer replays and check every recorded estimate."""

from __future__ import annotations

import argparse
from dataclasses import dataclass
from pathlib import Path
import platform
from time import perf_counter_ns

import cv2
import numpy as np
from rover_replay.geometry import Pose
from rover_replay.records import canonical, digest, parse, seal
from study_io import opencv

from . import archive, drive, ledger, sensor
from .drive import S

ARMS = ("hybrid", "incumbent")
PARTS = ("combined", "repeat")
IDENTITY = "timing-streams.json"
TIMES = ("timing-first.json", "timing-reverse.json")
FIELDS = (
    "estimate",
    "motion",
    "native",
    "forecast",
    "supported",
    "measured",
    "applied",
    "status",
)
KINDS = ("setup", "adjacent", "missing", "return", "disabled")


@dataclass(frozen=True)
class Packet:
    up: np.ndarray
    requests: np.ndarray
    gyro: np.ndarray
    frames: tuple
    active: tuple


def capture(case, x, hold):
    """Recover the original camera inputs. Physics and image generation are untimed."""
    c, opt, start, noise = case
    if start.proposal.held:
        raise ValueError("no timing on a refused start")
    rig = S.Inspector(c.ground, S.Motor(**c.motor))
    for _ in range(S.HISTORY):
        state = S.Rig.tick(rig, 0.0, 0.0)
    renderer = S.R.Renderer(opt.seed, opt.exposure)
    up = rig.data.body("base_link").xmat.reshape(3, 3)[2].copy() + noise[1]
    if not np.array_equal(x["up"], up):
        raise ValueError("different measured up vector")
    frames = []
    active = []
    for t in range(S.TICKS + 1):
        if t:
            state = rig.tick(*map(float, x["commands"][t - 1]))
        if not np.array_equal(state.pose, x["poses"][t]) or not np.array_equal(
            rig.data.qvel[3:6] + noise[0][t], x["gyro"][t]
        ):
            raise ValueError("replay trajectory or angular rate changed")
        if t % S.BLOCK == 0:
            i = t // S.BLOCK
            pair = None if i in opt.lost else renderer.capture(rig, i)
            if x["received"][i] != (pair is not None) or (
                pair is not None
                and not np.array_equal(
                    drive.stamp([pair.left, pair.right]), x["pixels"][i]
                )
            ):
                raise ValueError("different camera receipt")
            frames.append(pair)
            active.append((hold is None or t < hold) and i <= 70)
    return Packet(up, x["commands"], x["gyro"], tuple(frames), tuple(active))


def measure(name, packet):
    """Time only the construction and the 82 update calls."""
    start = perf_counter_ns()
    track = sensor.Track(name, packet.up, packet.frames[0])
    ns = [perf_counter_ns() - start]
    steps = []
    for i in range(1, 83):
        t = (i - 1) * S.BLOCK
        u = packet.requests[t : t + 5]
        w = packet.gyro[t : t + 6]
        pair = packet.frames[i]
        enabled = packet.active[i]
        start = perf_counter_ns()
        step = track.update(i, u, w, pair, enabled)
        ns.append(perf_counter_ns() - start)
        steps.append(step)
    return steps, ns


def confirm(steps, x, count):
    """The native trajectory is required throughout its own history."""
    if not 0 <= count <= 82 or len(steps) != 82:
        raise ValueError("invalid replay prefix")
    origin = x["estimate"][0]
    poses = [S.world(origin, Pose(*map(float, z.pose))) for z in steps]
    outputs = dict(
        estimate=np.array(poses),
        motion=np.stack([z.speed for z in steps]),
        status=np.array([ord(z.code) for z in steps], "u1"),
        **{
            k: np.stack([getattr(z, k) for z in steps])
            for k in ("native", "forecast", "supported", "measured", "applied")
        },
    )
    for k in FIELDS:
        begin = int(k == "estimate")
        if not np.array_equal(outputs[k][:count], x[k][begin : begin + count]):
            raise ValueError("timing changed the recorded " + k)
    return S.S.identify([outputs[k] for k in FIELDS])


def order(i, reverse=False):
    return ARMS[::-1] if (i + int(reverse)) % 2 else ARMS


def phase(i, begin, hold):
    if i == 0:
        return "setup"
    if i > 70 or (hold is not None and 5 * i >= hold):
        return "disabled"
    if begin <= i < begin + 8:
        return "missing"
    return "return" if i == begin + 8 else "adjacent"


def collect(root, evidence, reverse, pilot):
    opencv.serial()
    cv2.setRNGSeed(30)
    key = ledger.verify(evidence, pilot)
    source = parse((evidence / ledger.L.JSON).read_bytes())["origin"]
    bank = S.setup(True)
    traces = []
    records = []
    skipped = []
    n = 2 if pilot else 32
    for part in PARTS:
        store = archive.source(root, part, bank, pilot)
        if store.inventory()[1] != source["manifests"][part]:
            raise ValueError("different timed physical history")
        for row, raw in store.read():
            i = row["index"]
            if i >= n:
                break
            if row["arms"]["incumbent"]["summary"]["declined"]:
                skipped.append(f"{part}/{i}")
                continue
            x = {arm: {k: v[j] for k, v in raw.items()} for j, arm in enumerate(ARMS)}
            case = drive.scenario(store.recipe["seed"], part, row["source"], bank)
            change = archive.first(raw["commands"][0], raw["commands"][1])
            count = 82 if change is None else change // 5
            for producer in order(i):
                hold = row["arms"][producer]["summary"]["first_hold"]
                packet = capture(case, x[producer], hold)
                if not traces:
                    for arm in ARMS:
                        measure(arm, packet)
                ids = {}
                ns = {}
                sequence = order(len(traces), reverse)
                for arm in sequence:
                    steps, ns[arm] = measure(arm, packet)
                    ids[arm] = confirm(steps, x[arm], 82 if arm == producer else count)
                traces.append(
                    dict(
                        part=part,
                        index=i,
                        producer=producer,
                        begin=row["lost"][0],
                        hold=hold,
                        common=count,
                        outputs=ids,
                        images=row["views"][producer],
                    )
                )
                records.append(dict(first=sequence[0], ns=ns))
            if i % 8 == 7:
                print(part, i + 1, n, flush=True)
    identity = dict(
        format="outage-timing-streams-1",
        scope="synthetic",
        pilot=pilot,
        source=key,
        requests=n * len(PARTS),
        refusals=skipped,
        rows=traces,
        design=digest(Path(__file__).with_name("TIMING.md").read_bytes()),
        code=digest(Path(__file__).read_bytes()),
    )
    return identity, records


def describe(x):
    data = np.asarray(x, float) * 1e-6
    return dict(n=len(data), **ledger.L.describe(data)) if len(data) else None


def summary(identity, records, reverse):
    moments = {arm: {k: [] for k in KINDS} for arm in ARMS}
    totals = {arm: [] for arm in ARMS}
    groups = identity["rows"]
    if (
        not groups
        or len(groups) % 2
        or len(groups) + 2 * len(identity["refusals"]) != 2 * identity["requests"]
    ):
        raise ValueError("incomplete timing run")
    for j, (row, record) in enumerate(zip(groups, records, strict=True)):
        if (
            record["first"] != order(j, reverse)[0]
            or row["producer"] != order(row["index"])[j % 2]
        ):
            raise ValueError("wrong timing order")
        if j % 2 and any(
            groups[j - 1][k] != row[k] for k in ("part", "index", "common", "begin")
        ):
            raise ValueError("unmatched paired timing history")
        for arm in ARMS:
            times = record["ns"][arm]
            if len(times) != 83 or any(type(t) is not int or t <= 0 for t in times):
                raise ValueError("timing count or duration")
            totals[arm].append(sum(times))
            for i, t in enumerate(times):
                moments[arm][phase(i, row["begin"], row["hold"])].append(t)
    report = {
        arm: dict(
            total_ms=describe(totals[arm]),
            **{k + "_ms": describe(v) for k, v in moments[arm].items()},
        )
        for arm in ARMS
    }
    report["paired_total_delta_ms"] = describe(
        np.subtract(*[totals[arm] for arm in ARMS])
    )
    return ledger.L.rounded(report)


def save(root, evidence, out, reverse=False, pilot=False):
    identity, rows = collect(root, evidence, reverse, pilot)
    raw = canonical(identity) + b"\n"
    if reverse:
        if (out / IDENTITY).read_bytes() != raw:
            raise ValueError("different passive output in reversed order")
    else:
        seal(out / IDENTITY, raw)
    payload = dict(
        format="outage-latency-1",
        scope="synthetic",
        source=digest(raw),
        reversed=reverse,
        machine=platform.machine(),
        python=platform.python_version(),
        numpy=np.__version__,
        opencv=opencv.verify(),
        records=rows,
        summary=summary(identity, rows, reverse),
    )
    data = canonical(payload) + b"\n"
    seal(out / TIMES[int(reverse)], data)
    return digest(data)


def verify(out, evidence=ledger.HERE):
    identity = (out / IDENTITY).read_bytes()
    info = parse(identity)
    pilot = info["pilot"]
    key = digest((evidence / ledger.L.JSON).read_bytes())
    if (
        info["source"] != key
        or info["requests"] != (4 if pilot else 64)
        or info["code"] != digest(Path(__file__).read_bytes())
        or info["design"] != digest(Path(__file__).with_name("TIMING.md").read_bytes())
    ):
        raise ValueError("different timing design or trajectories")
    cases = ledger.read((evidence / ledger.L.CSV).read_bytes(), pilot)
    active = []
    skipped = []
    for part in PARTS:
        for index, trial in enumerate(cases[part][: info["requests"] // 2]):
            if trial["incumbent"]["declined"]:
                skipped.append(f"{part}/{index}")
                continue
            for producer in order(index):
                z = trial[producer]
                hold = z["hold_ms"]
                active.append(
                    (
                        part,
                        index,
                        producer,
                        z["first_gap_ms"] // 100,
                        hold // 20 if hold else None,
                    )
                )
    if info["refusals"] != skipped or active != [
        tuple(x[k] for k in ("part", "index", "producer", "begin", "hold"))
        for x in info["rows"]
    ]:
        raise ValueError("different timing cohort")
    output = []
    for i, name in enumerate(TIMES):
        raw = (out / name).read_bytes()
        record = parse(raw)
        if (
            record["source"] != digest(identity)
            or record["reversed"] != bool(i)
            or record["summary"] != summary(info, record["records"], bool(i))
        ):
            raise ValueError("different timing measurement")
        output.append(digest(raw))
    return output


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("evidence", type=Path)
    p.add_argument("out", type=Path)
    p.add_argument("--root", type=Path)
    p.add_argument("--reverse", action="store_true")
    p.add_argument("--pilot", action="store_true")
    args = p.parse_args()
    if args.root is None:
        if args.reverse or args.pilot:
            p.error("need the measured archive to run the timers")
        print(verify(args.out, args.evidence))
    else:
        print(save(**vars(args)))


if __name__ == "__main__":
    main()
