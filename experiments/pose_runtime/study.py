"""Compare exact optical results on freshly rendered release windows."""

from __future__ import annotations
import argparse
from dataclasses import asdict, replace
from pathlib import Path
import cv2 as cv
import numpy as np
from active_grasp.summary import estimate
from grip_recourse.bench import timed, describe
from optical_release import instrument as I, trial as O, score as S
from release_mixture import trial as T
from release_reference import rays
from rover_replay.records import canonical, digest, natural
from . import reader as R, rotation as U

SIZES = dict(matched=48, appearance=48, negative=24)
METHODS = ("reference", "prefix", "maps")
START = 1295100000
PILOT = 1295120000


def fixture(part, index, pilot):
    natural(index, 0, (4 if pilot else SIZES[part]) - 1)
    item = O.T.fixture(part, index, pilot)
    return replace(
        item, seed=(PILOT if pilot else START) + 1000 * list(SIZES).index(part) + index
    )


def build():
    banks = dict(reference=None)
    costs = {}
    for label in METHODS[1:]:
        bank, dt = timed(lambda: U.Bank.build(cache=label == "maps"))
        banks[label] = bank
        costs[label] = dict(cpu_ms=float(dt[0]), wall_ms=float(dt[1]))
    return banks, costs


def inspect(eyes, z, slides, goal, limits, bank):
    review = R.inspect(eyes, z, slides, goal, limits, bank)
    state = S.require_jaw(review["optical_interval"], review["closed_then_open"])
    return dict(review=review, state=state)


def compare(banks, inputs, index):
    shift = index % len(METHODS)
    values = {}
    times = {}
    for method in METHODS[shift:] + METHODS[:shift]:
        result, dt = timed(lambda: inspect(*inputs, banks[method]))
        times[method] = dt
        values[method] = result
    raw = canonical(values["reference"])
    for method, x in values.items():
        if canonical(x) != raw:
            raise ValueError("optical measurement changed on " + method)
    summary = values["reference"]
    record = dict(
        depth=digest(inputs[1].astype("<f4", copy=False).tobytes()),
        transforms=digest(canonical(inputs[0])),
        status=summary["review"]["view"]["status"],
        pose=summary["review"]["view"]["estimates"]["paired"],
        state=summary["state"],
        distance_mm=summary["review"]["distance_mm"],
        radius_mm=summary["review"]["radius_mm"],
        receipt=digest(raw),
    )
    return record, times


def group(part, pilot, b, banks, limits):
    records = []
    times = {k: [] for k in METHODS}
    count = dict.fromkeys(O.EVENTS, 0)
    selected = []
    altered = []
    for i in range(4 if pilot else SIZES[part]):
        item = fixture(part, i, pilot)
        plan, choice, views = O.approach(item, b)
        record = dict(
            index=i,
            scene=asdict(item),
            plan=digest(canonical(plan)),
            views={},
            transfer=None,
        )
        read = None
        if choice and item.label == "pick":
            run = I.launch(item, choice.release)
            obs = T.follow(run, item.seed)
            cameras = views[0]["cameras"]
            depth = rays.expose(run.sim, obs.window, cameras, item.seed, item.style)
            slides = O.gripper(run.result.get("trace", ()), obs)
            if depth is not None:
                inputs = (cameras, depth, slides, plan["marker_mm"], limits)
                if not selected:
                    compare(banks, inputs, 0)
                view, elapsed = compare(banks, inputs, len(selected))
                record["views"]["nominal"] = view
                selected.append(i)
                for k, value in elapsed.items():
                    times[k].append(value)
                if len(altered) < (1 if pilot else 8):
                    altered.append(i)
                    for key in O.ALTERED:
                        pair = O.altered(cameras, depth, item.seed, key)
                        changed, _ = compare(banks, (*pair, *inputs[2:]), i)
                        record["views"][key] = changed
            read = O.measure(
                run,
                obs,
                cameras,
                depth,
                obs.force_n is not None and T.magnitude(item.seed) > 0,
            )
            T.label(item, choice, run, obs, read, plan["marker_mm"])
            record.update(
                transfer=read["transfer"], reason=read["reason"], truth=read["truth"]
            )
            if depth is not None:
                verdict = S.decisions(
                    plan["marker_mm"],
                    plan["selection"],
                    read["jaw"],
                    read["view"],
                    limits,
                )
                if (
                    view["pose"] != read["view"]["estimates"]["paired"]
                    or verdict["jaw_interval"] != view["state"]
                ):
                    raise ValueError("independent reference replay mismatch")
        flags = O.events(dict(plan=plan, measurements=dict(nominal=read)), "nominal")
        record["events"] = flags
        for k, v in flags.items():
            count[k] += int(v)
        records.append(record)
    timing = {}
    if selected:
        for name, y in times.items():
            delta = np.subtract(y, times["reference"])
            timing[name] = dict(
                **describe(y),
                minus_reference={
                    k: estimate(delta[:, j], percent=False)
                    for j, k in enumerate(("cpu_ms", "wall_ms"))
                },
            )
    return dict(
        starts=len(records),
        events=count,
        available_indices=selected,
        stress_indices=altered,
        records=records,
    ), timing


def study(pilot):
    b = O.E.Readers.load()
    limits = R.R.issued()
    banks, startup = build()
    groups = {}
    timing = {}
    for part in SIZES:
        groups[part], timing[part] = group(part, pilot, b, banks, limits)
        print(part, groups[part]["events"], flush=True)
    report = dict(
        format="optical-runtime-equivalence-v1",
        scope="synthetic",
        approval=False,
        pilot=pilot,
        methods=list(METHODS),
        prefix=list(U.PREFIX),
        coarse=len(U.P.ANGLES),
        cached=sum(v is not None for v in banks["maps"].maps),
        bytes={k: v.bytes for k, v in banks.items() if v is not None},
        groups=groups,
        limits=R.R.PROFILE,
        source=digest(Path(__file__).read_bytes()),
        modules={
            m.__name__: digest(Path(m.__file__).read_bytes())
            for m in (O, I, T, rays, R, R.D, R.refine, U, U.P)
        },
        numpy=np.__version__,
        opencv=cv.__version__,
        mujoco=O.mujoco.mj_versionString(),
    )
    clocks = dict(
        format="optical-runtime-benchmark-v1",
        scope="synthetic",
        approval=False,
        pilot=pilot,
        startup=startup,
        groups=timing,
    )
    return report, clocks


def main():
    p = argparse.ArgumentParser(description=__doc__)
    O.arguments(p)
    a = p.parse_args()
    cv.setNumThreads(1)
    report, clocks = study(a.pilot)
    sha = R.R.save(a.root / "report.json", canonical(report) + b"\n", a.verify)
    print(sha)
    if not a.verify:
        clocks.update(report=sha)
        print(R.R.save(a.root / "timing.json", canonical(clocks) + b"\n", False))


if __name__ == "__main__":
    main()
