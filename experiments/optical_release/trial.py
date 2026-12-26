"""Measure the post-transfer cameras after freezing a projected release command."""

from __future__ import annotations

import argparse
from dataclasses import asdict, replace
from pathlib import Path

import cv2 as cv
import mujoco
import numpy as np

from active_grasp import archive as A, calibrate
from arm_direct import estimate as E, projection, reader as R
from arm_futures import trial as T
from grasp_revisit import recording as recording
from grip_depth import pair_review
from rover_replay.records import canonical, digest, natural
from study_io.blocks import Archive

from . import detector as D, instrument as I, pose, refine

SIZES = dict(calibration=96, matched=144, appearance=96, negative=72)
EXPOSURES = ("settled", "pulse")
ALTERED = ("one_shift", "both_shift", "missing")
STOPPED = ("slip", "stuck")
ALL = EXPOSURES + ALTERED + STOPPED
EVENTS = (
    "holds",
    "wrong_tool",
    "mechanical_refusal",
    "mechanical",
    "verified",
    "lost",
    "unintended_contact",
    "other_failure",
    "settled",
    "within_5",
    "observed",
    "jaw",
    "optical",
    "applied",
)
START = 1290100000
PILOT = 1290120000


def fixture(part, i, pilot=False):
    natural(i, 0, (12 if pilot else SIZES[part]) - 1)
    item = T.fixture("matched" if part == "calibration" else part, i, pilot)
    return replace(
        item, seed=(PILOT if pilot else START) + 1000 * list(SIZES).index(part) + i
    )


def cases(part, i, pilot=False):
    keys = EXPOSURES
    if part == "matched":
        keys += ALTERED
    if part in ("matched", "appearance") and i < (4 if pilot else 24):
        keys += STOPPED
    return keys


def marker(seed):
    rng = np.random.default_rng([seed, 91776])
    theta = rng.uniform(-np.pi, np.pi)
    return 12 * np.sqrt(rng.random()) * np.array([np.cos(theta), np.sin(theta)])


def approach(item, readers):
    views = calibrate.unpack(item)
    scene = E.observe(*views, readers)
    point = marker(item.seed)
    choice = R.choose(scene, point, readers.model, "projected") if scene.bank else None
    if (choice is not None) != scene.source.proposed:
        raise ValueError("unexpected change in admitted grip")
    snapshot = dict(
        capture=digest(canonical(views[0])),
        marker_mm=point.tolist(),
        grip=recording.describe(scene.source),
        selection=choice.record() if choice else None,
        command=dict(
            pick=asdict(choice.release.choice.pick),
            landing=asdict(choice.release.landing),
            axes=R.C.axes(scene.source).tolist(),
        )
        if choice
        else None,
    )
    return snapshot, choice, views


def verified(run):
    return bool(
        run.result["outcome"] == "verified"
        and run.witness
        and run.witness["phase"] == "verified"
        and not run.result["unintended_contact"]
    )


def altered(cameras, depth, seed, key):
    if key not in ALTERED:
        return cameras, depth
    if key == "missing":
        other = depth.copy()
        other[1] = np.nan
        return cameras, other
    theta = np.random.default_rng([seed, 85492]).uniform(-np.pi, np.pi)
    shift = 0.008 * np.array([np.cos(theta), np.sin(theta), 0])
    out = []
    for i, c in enumerate(cameras):
        if i == 1 and key == "one_shift":
            out.append(c)
            continue
        t = np.subtract(c["translation_m"], np.array(c["rotation"]) @ shift)
        out.append(
            dict(
                c,
                translation_m=t.tolist(),
                calibration_id="shift-" + digest(canonical([c, t.tolist()]))[:24],
            )
        )
    return out, depth


def gripper(trace, obs):
    """Extract slide positions only. The release reason never reaches this test."""
    if len(obs.window) != I.WINDOW:
        return None
    return dict(
        closed=any(min(p[8:10]) > 0.012 for p in trace),
        slides_m=[s.qpos[5:7].tolist() for _, s in obs.window],
    )


def measure(run, obs, eyes, depth, applied):
    slides = gripper(run.result.get("trace", ()), obs)
    jaw = D.jaws(**slides) if slides else None
    view = D.measure(eyes, depth, ablations=True) if depth is not None else None
    raw = run.result
    return dict(
        applied=applied,
        transfer=digest(canonical(raw)),
        witness=digest(canonical(run.witness)) if run.witness else None,
        phase=raw["outcome"],
        reason=raw.get("reason"),
        ledger=run.witness["phase"] if run.witness else None,
        lost=raw.get("reason") == "lost_grip",
        unintended_contact=bool(raw.get("unintended_contact") or obs.hit),
        prefix=digest(canonical(T.prefix(raw))) if raw.get("departed") else None,
        hold_ms=raw.get("elapsed_ms"),
        force_n=list(obs.force_n) if obs.force_n is not None else None,
        added_contact=obs.hit,
        timestamps=obs.timestamps(),
        calibration=digest(canonical(eyes)),
        depth=digest(depth.astype("<f4", copy=False).tobytes())
        if depth is not None
        else None,
        slides=slides,
        jaw=jaw,
        view=view,
    )


def observe(item, choice, views, keys, collect):
    """All nominal and altered camera measurements precede geometric scoring."""
    d = choice.release
    run = I.launch(item, d)
    complete = verified(run)
    cameras = views[0]["cameras"]
    readings = {}
    payload = {}
    outcomes = {}
    for k in keys:
        pair = k in ALTERED
        stopped = k in STOPPED
        current = I.launch(item, d, k) if stopped and complete else run
        if k == "settled":
            obs = I.follow(run, item.seed, False) if complete else I.stopped(run)
            depth = I.expose(current.sim, obs.window, cameras, item.seed, item.style)
            initial = (obs, depth)
        elif pair or not complete:
            obs, depth = initial
        else:
            obs = I.stopped(current) if stopped else I.follow(run, item.seed, True)
            depth = I.expose(current.sim, obs.window, cameras, item.seed, item.style)
        eyes, z = (
            altered(cameras, depth, item.seed, k)
            if depth is not None
            else (cameras, None)
        )
        reading = measure(
            current,
            obs,
            eyes,
            z,
            complete and (k == "pulse" or stopped) or pair and z is not None,
        )
        readings[k] = reading
        outcomes[k] = (current, obs)
        if collect:
            payload[k] = (current, obs, eyes, z)
    grip = d.choice.pick.chosen
    _, mask = T.T.scene.sequence(
        item.seed,
        item.label,
        item.style,
        look=T.T.head_data.LOOKS[grip.index],
        sample=1 + grip.index * 8,
        count=1,
        barriers=item.obstacles(),
    )
    visible = bool(mask.hit(grip.pixel))
    point = marker(item.seed)
    for k, read in readings.items():
        current, obs = outcomes[k]
        truth = I.labels(current, obs, point) if obs.window else None
        if truth is not None and not visible:
            truth.update(settled=False, hit=False)
        read.update(
            visible=visible, verified=visible and verified(current), truth=truth
        )
    return readings, payload


def evaluate(part, i, readers, pilot, *, collect=False):
    item = fixture(part, i, pilot)
    keys = cases(part, i, pilot)
    plan, choice, views = approach(item, readers)
    receipt = digest(canonical(plan))
    readings = dict.fromkeys(keys)
    values = {}
    if item.label == "pick" and choice:
        readings, values = observe(item, choice, views, keys, collect)
    row = dict(
        index=i, scene=asdict(item), plan=plan, receipt=receipt, measurements=readings
    )
    return row, (item, choice, views, values)


def events(row, key):
    report = dict.fromkeys(EVENTS, False)
    m = row["measurements"][key]
    if m is None:
        report["holds"] = row["plan"]["command"] is None
        report["wrong_tool"] = not report["holds"]
        return report
    for field in ("verified", "lost", "unintended_contact", "applied"):
        report[field] = m[field]
    report.update(
        mechanical_refusal=m["ledger"] is None,
        mechanical=m["ledger"] is not None,
        other_failure=m["ledger"] is not None
        and not any(m[k] for k in ("verified", "unintended_contact", "lost")),
        settled=bool(m["truth"] and m["truth"]["settled"]),
        within_5=bool(m["truth"] and m["truth"]["hit"]),
        observed=m["view"] is not None,
        jaw=m["jaw"] is True,
        optical=bool(m["view"] and m["view"]["status"] == "available"),
    )
    return report


def validate_sensor(read, point):
    view = read["view"]
    truth = read["truth"]
    times = read["timestamps"]
    slides = read["slides"]
    if (
        read["jaw"] != (D.jaws(**slides) if slides else None)
        or read["verified"]
        != bool(
            read["visible"]
            and read["phase"] == "verified"
            and read["ledger"] == "verified"
            and (not read["unintended_contact"] or read["added_contact"])
        )
        or read["lost"] != (read["reason"] == "lost_grip")
        or bool(times) != (truth is not None)
        or len(times) > I.WINDOW
        or any(b <= a for a, b in zip(times, times[1:]))
        or (len(times) == I.WINDOW) != (slides is not None)
        or (view is not None) != (slides is not None)
        or (view is not None) != (read["depth"] is not None)
    ):
        raise ValueError("different optical or gripper observations")
    if (
        read["force_n"] is not None
        and read["added_contact"] is None
        and times != [read["hold_ms"] + 300 + t for t in range(320, 401, 20)]
    ):
        raise ValueError("different follow-up times")
    if truth:
        if (
            truth["transfer"] != read["transfer"]
            or truth["ledger"] != read["ledger"]
            or truth["settled"]
            and (
                not read["verified"]
                or not truth["supported"]
                or read["unintended_contact"]
            )
            or abs(D.distance(truth, point) - truth["distance_mm"]) > 1e-7
            or truth["hit"] != (truth["settled"] and truth["distance_mm"] <= 5)
        ):
            raise ValueError("different endpoint measurements")
    if view:
        q = view["observations"]
        compare = D.compare(q["pair"], q["first"], q["second"])
        if (
            compare
            != (
                view["spread_mm"],
                view["spread_yaw_rad"],
                view["status"],
                view["scale_mm"],
            )
            or set(view["estimates"]) != set(D.METHODS)
            or view["estimates"]["paired"]
            != (q["pair"]["edge"] if compare[2] == "available" else None)
            or view["estimates"]["single"] != q["first"]["edge"]
        ):
            raise ValueError("different optical estimates")


def vector(row, part, pilot):
    index = row["index"]
    readings = row["measurements"]
    plan = row["plan"]
    point = marker(row["scene"]["seed"])
    launched = plan["command"] is not None and row["scene"]["label"] == "pick"
    if (
        row["receipt"] != digest(canonical(plan))
        or plan["marker_mm"] != point.tolist()
        or (plan["selection"] is None) != (plan["command"] is None)
        or (plan["command"] is not None) != plan["grip"]["proposed"]
        or set(readings) != set(cases(part, index, pilot))
        or any((value is not None) != launched for value in readings.values())
    ):
        raise ValueError("missing command or incorrect start")
    base = readings["settled"]
    data = np.zeros((len(ALL), 1 + len(EVENTS)), np.uint8)
    for key, read in readings.items():
        if read:
            validate_sensor(read, point)
            complete = (
                base["phase"] == "verified"
                and base["ledger"] == "verified"
                and (
                    not base["unintended_contact"] or base["added_contact"] is not None
                )
            )
            if (
                base["prefix"] != read["prefix"]
                or read["applied"]
                != (
                    complete
                    and (key == "pulse" or key in STOPPED)
                    or key in ALTERED
                    and read["view"] is not None
                )
                or key not in STOPPED
                and base["transfer"] != read["transfer"]
                or key in STOPPED
                and complete
                and (
                    read["transfer"] == base["transfer"] or read["force_n"] is not None
                )
                or key in ALTERED
                and (
                    read["truth"] != base["truth"]
                    or read["slides"] != base["slides"]
                    or key != "missing"
                    and read["depth"] != base["depth"]
                    or key == "missing"
                    and read["view"]
                    and read["view"]["status"] == "available"
                )
                or key == "pulse"
                and complete
                and read["force_n"] != I.force(row["scene"]["seed"]).tolist()
                or key == "settled"
                and complete
                and read["force_n"] != [0.0] * 3
            ):
                raise ValueError("changed pre-intervention state or source recording")
        flags = events(row, key)
        data[ALL.index(key)] = [1, *[flags[k] for k in EVENTS]]
    return data


def generate(part, i, b, pilot):
    row, _ = evaluate(part, i, b, pilot)
    return row, dict(events=vector(row, part, pilot))


def repository(folder, part, b, pilot):
    def check(arrays, n):
        y = arrays["events"]
        if (
            set(arrays) != {"events"}
            or y.dtype != np.uint8
            or y.max() > 1
            or y.shape != (n, len(ALL), len(EVENTS) + 1)
        ):
            raise ValueError("bad post-transfer incident array")

    recipe = dict(
        format="optical-release-study-v1",
        scope="synthetic",
        approval=False,
        part=part,
        pilot=pilot,
        groups=12 if pilot else SIZES[part],
        chunk=3 if pilot else 6,
        methods=list(D.METHODS),
        conditions=list(ALL),
        events=["eligible", *EVENTS],
        prior=A.code(),
        profile=E.PROFILE,
        calibration=b.key,
        witness=A.previous.PROFILE.sha256,
        trial=digest(Path(__file__).read_bytes()),
        sources={
            m.__name__: digest(Path(m.__file__).read_bytes())
            for m in (
                I,
                D,
                pose,
                refine,
                pair_review,
                R,
                projection,
                E,
                R.C,
                E.P,
                T,
                T.T,
                I.scene,
                I.guard_trial,
                I.pick_trial,
            )
        },
        numpy=np.__version__,
        opencv=cv.__version__,
        mujoco=mujoco.mj_versionString(),
    )
    return Archive(folder / part, recipe, check)


def load(folder, part, b, pilot):
    src = repository(folder, part, b, pilot)
    rows = []
    for i, (row, data) in enumerate(src.read()):
        if (
            row["index"] != i
            or row["scene"] != asdict(fixture(part, i, pilot))
            or not np.array_equal(vector(row, part, pilot), data["events"])
        ):
            raise ValueError("changed post-transfer measurements")
        rows.append(row)
    return rows, src.inventory()[1]


def arguments(p):
    p.add_argument("root", type=Path)
    p.add_argument("--pilot", action="store_true")
    p.add_argument("--verify", action="store_true")


def main():
    p = argparse.ArgumentParser(description=__doc__)
    arguments(p)
    p.add_argument("parts", nargs="+", choices=tuple(SIZES))
    a = p.parse_args()
    cv.setNumThreads(1)
    b = E.Readers.load()
    for part in a.parts:
        src = repository(a.root, part, b, a.pilot)
        key = src.publish(
            lambda i: generate(part, i, b, a.pilot),
            verify=a.verify,
            progress=lambda n, t: print(
                part, n, src.recipe["groups"], round(t, 1), flush=True
            ),
        )
        rows, verified_key = load(a.root, part, b, a.pilot)
        if key != verified_key:
            raise ValueError("changed post-transfer archive")
        print(part, key, len(rows), flush=True)


if __name__ == "__main__":
    main()
