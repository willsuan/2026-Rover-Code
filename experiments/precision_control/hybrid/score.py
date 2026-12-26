"""Recreate motion, camera opportunities and controller prefixes before scoring."""

from __future__ import annotations

import argparse
from pathlib import Path
from time import perf_counter

import cv2
import numpy as np
from camera_tracking import score as original
from rover_dynamics.scores import wrapped
from rover_replay import local_motion
from rover_replay.records import canonical, digest
from study_io import opencv
from trajectory_study import route

from .. import audit, interventions, ledger as prior
from . import archive, drive, ledger, predict, sensor
from .drive import ARMS, PARTS, S


def projected(path, anchor, end):
    """Two displacement estimates independently expressed in their own anchor axes."""
    segment = path[[anchor, end - 1, end]]
    return route.local(segment, segment[0])[1:, :2]


def gap_values(x, native, begin, end):
    """These diagnostics use solver truth after a drive. They never affect motion."""
    anchor = begin - 1
    truth = x["poses"][:: S.BLOCK]
    reference = projected(truth, anchor, end)

    def errors(path):
        return np.linalg.norm(projected(path, anchor, end) - reference, axis=1)

    old = errors(native)
    current = errors(x["estimate"])
    poses = truth[anchor:end]
    delta = np.diff(poses[:, :2], axis=0)
    mid = poses[:-1, 2] + 0.5 * wrapped(np.diff(poses[:, 2]))
    forward = (np.cos(mid) * delta[:, 0] + np.sin(mid) * delta[:, 1]) / 0.1

    def velocity(key):
        return float(np.mean(abs(x[key][anchor : end - 1, 0] - forward)))

    def pair(at):
        i, j = 5 * (at - 2), 5 * at
        speed = (
            np.linalg.norm(np.diff(x["poses"][i : j + 1, :2], axis=0), axis=1).sum()
            / 0.2
        )
        return np.array([x["commands"][i:j].mean(), speed])

    request, slowing = pair(anchor) - pair(end)
    return dict(
        last_native_m=float(old[0]),
        last_m=float(current[0]),
        return_native_m=float(old[1]),
        return_m=float(current[1]),
        before_mps=velocity("native"),
        after_mps=velocity("motion"),
        request_drop_mps=float(request),
        speed_drop_mps=float(slowing),
    )


def first_return(x, arm, anchor, end, native, forecast):
    """Subtract the forecast displacement from the raw endpoint registration."""
    i = end - 1
    codes = x["status"].tobytes().decode("ascii")
    rule = sensor.METHODS[arm][1]
    if (
        codes[:i] + codes[i + 1 :] != "." * 81
        or codes[i] not in sensor.STATUS
        or codes[i] == "."
    ):
        raise ValueError("return update outside its first receipt")
    code = codes[i]
    for key in ("measured", "applied"):
        if (
            x[key][:i].any()
            or x[key][i + 1 :].any()
            or (code not in "AC" and x[key][i].any())
        ):
            raise ValueError("unmatched return correction")
    if code in "AC":
        old = projected(native, anchor, end)[1]
        estimated = projected(forecast, anchor, end)[1]
        observed = x["measured"][i]
        theta = native[anchor, 2] - native[0, 2]
        c, s = np.cos(theta), np.sin(theta)
        delta = np.array([[c, -s], [s, c]]) @ (observed - (estimated - old))
        length = np.linalg.norm(delta)
        cap = rule == "refine" and length > sensor.MAX_JUMP
        if (
            cap != (code == "C")
            or (
                rule == "refine"
                and np.linalg.norm(old + observed) > 0.145 * (end - anchor) + 0.08000001
            )
            or not np.allclose(
                x["applied"][i],
                delta * (sensor.MAX_JUMP / length) if cap else delta,
                rtol=0,
                atol=1e-10,
            )
        ):
            raise ValueError(
                "double counted forecast or moved outside the return bound"
            )
    return code, float(np.linalg.norm(x["applied"][i]))


def replay_speed(x, arm, hold, anchor, end):
    """A frozen forecast consumes an issued prefix. Never ask for the outage length."""
    low = max(0, anchor - predict.PAST)
    eligible = bool(predict.available(x["supported"][low:anchor]))
    selected = sensor.METHODS[arm][0]
    expected = x["native"].copy()
    active = np.zeros_like(x["forecast"])
    if eligible and selected != "native":
        commands = x["commands"].reshape(route.LENGTH, S.BLOCK, 2).mean(1).astype("f4")
        model = predict.Forecast(selected, commands[low:anchor], expected[low:anchor])
        for i in range(anchor, min(end, anchor + predict.MAXIMUM)):
            if hold is not None and hold <= (i + 1) * S.BLOCK:
                break
            active[i] = True
            expected[i, 0] = model.advance(i - anchor + 1, commands[i], expected[i])
    if not np.array_equal(active, x["forecast"]) or not np.array_equal(
        expected, x["motion"]
    ):
        raise ValueError("different brief-loss forecast or stale speed")
    return eligible, int(active.sum())


def prior_speed(x):
    """Validate fallback intervals against the original no-wheel model directly."""
    previous = local_motion.Reader("none")
    requests = x["commands"].reshape(route.LENGTH, S.BLOCK, 2).mean(1).astype("f4")
    for i, (u, z) in enumerate(zip(requests, x["native"], strict=True)):
        sample = previous.feed(tuple(map(float, u)), (), float(z[2]))
        if not x["supported"][i] and not np.array_equal(
            z[:2], np.array([sample.forward, sample.lateral], "f4")
        ):
            raise ValueError("unsupported velocity differs from the no-wheel prior")


def observe(row, arm, x):
    law = row["arms"][arm]["summary"]
    lost = row["lost"]
    origin = x["estimate"][0]
    native = original.recover({"motion": x["native"]}, origin)
    audit.confirm_sensor(
        "incumbent",
        x | {"motion": x["native"], "estimate": native},
        law["declined"],
        lost,
        row["views"][arm],
    )
    if not law["declined"]:
        prior_speed(x)
    integrated = original.recover(x, origin)
    c, s = np.cos(origin[2]), np.sin(origin[2])
    predicted = integrated.copy()
    predicted[1:, :2] += x["applied"].cumsum(0) @ np.array([[c, s], [-s, c]])
    if not np.allclose(x["estimate"], predicted, atol=1e-10, rtol=0):
        raise ValueError("camera history contains an unexplained pose change")
    clock = {}
    if lost and lost[0] > 0:
        begin, end = lost[0], lost[-1] + 1
        if lost != list(range(begin, end)):
            raise ValueError("discontinuous test outage")
        clock = dict(first_gap_ms=begin * 100, receipt_ms=end * 100)
    if law["declined"] or not clock:
        if (
            x["applied"].any()
            or x["measured"].any()
            or x["forecast"].any()
            or x["status"].tobytes() != b"." * route.LENGTH
        ):
            raise ValueError("correction without a loss and usable endpoints")
        return clock
    anchor = begin - 1
    eligible, n = replay_speed(x, arm, law["first_hold"], anchor, end)
    code, jump = first_return(x, arm, anchor, end, native, integrated)
    return dict(
        **clock,
        anchor_support=int(eligible),
        forecast_slots=n,
        return_code=code,
        shift_m=jump,
        **gap_values(x, native, begin, end),
    )


def trial(config, bank, row, raw, *, original_images=None):
    index = row["source"]
    part = config["part"]
    if index != row["index"] + config["offset"]:
        raise ValueError("changed road index")
    base = drive.original(part)
    _, opt = S.course(
        config["seed"],
        "test" if base == "ordinary" else base if base in S.SIZES else "combined",
        index,
    )
    standard = list(range(83)) if base == "blind" else list(opt.lost)
    if list(drive.outage(part, index, standard)) != row["lost"]:
        raise ValueError("changed loss schedule")
    c, origin = audit.survey(
        dict(config, part=base),
        bank,
        dict(row, index=index, lost=standard),
        raw,
        ARMS,
    )
    result = {}
    for j, arm in enumerate(ARMS):
        x = {k: v[j] for k, v in raw.items()}
        z = observe(row, arm, x)
        changed = archive.clock(raw, j, ARMS.index("incumbent"))
        z["changed_ms"] = None if changed is None else 20 * changed
        if original_images is not None:
            prior_run = {k: v[j] for k, v in original_images.items()}
            z["image_delta_ms"], z["request_delta_ms"] = interventions.times(
                prior_run, x
            )
        result[arm] = audit.measure(c, bank.settings, row, arm, x) | z
    reference = row["arms"]["incumbent"]["summary"]
    stationary = digest(
        canonical(
            [
                row["first"],
                reference["knots_m"],
                reference["clearance_m"],
                reference["coverage"],
                digest(raw["intended"][0].tobytes()),
                digest(raw["up"][0].tobytes()),
            ]
        )
    )
    return result, origin, stationary


def collect(root, pilot, progress=None):
    if PARTS != ledger.PARTS or ARMS != ledger.ARMS or sensor.STATUS != ledger.STATUS:
        raise ValueError("different loss comparison")
    opencv.serial()
    cv2.setRNGSeed(30)
    bank = S.setup(True)
    controls = {}
    independent = set()
    manifests = {}
    panels = {}
    begin = perf_counter()
    for part in PARTS:
        repo = archive.source(root, part, bank, pilot)
        manifests[part] = repo.inventory()[1]
        matched = part not in ("ordinary", "combined", "repeat", "changed")
        comparator = (
            archive.source(root, "combined", bank, pilot).read() if matched else None
        )
        current = []
        for row, x in repo.read():
            i = row["index"]
            other = None
            if matched:
                previous, other = next(comparator)
                if previous["index"] != i:
                    raise ValueError("different combined counterpart")
            z, source, survey = trial(repo.recipe, bank, row, x, original_images=other)
            if part in ("ordinary", "combined", "repeat"):
                if source in independent:
                    raise ValueError("duplicated course")
                independent.add(source)
                if part == "combined":
                    controls[i] = (source, survey)
            elif source != controls[i][0] or (matched and survey != controls[i][1]):
                raise ValueError("different paired course or stationary observation")
            current.append(z)
            if progress and (
                len(current) % 32 == 0 or len(current) == repo.recipe["groups"]
            ):
                progress(part, len(current), perf_counter() - begin)
        panels[part] = current
    origin = dict(
        manifests=manifests,
        profiles=repo.recipe["profiles"],
        versions=repo.recipe["versions"],
        protocol=repo.recipe["protocol"],
        independent=len(independent),
        requests=sum(map(len, panels.values())),
        decisions=sum(
            z["calls"]
            for panel in panels.values()
            for row in panel
            for z in row.values()
        ),
        scorer={
            str(p.relative_to(Path(__file__).parent.parent)): digest(p.read_bytes())
            for p in (
                Path(__file__),
                Path(audit.__file__),
                Path(ledger.__file__),
                Path(prior.__file__),
                Path(interventions.__file__),
            )
        },
    )
    return ledger.export(panels), origin


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("root", type=Path)
    parser.add_argument("out", type=Path)
    parser.add_argument("--pilot", action="store_true")
    parser.add_argument("--verify", action="store_true")
    args = parser.parse_args()
    data, origin = collect(
        args.root, args.pilot, lambda p, n, t: print(p, n, round(t, 1), flush=True)
    )
    print(ledger.save(args.out, data, origin, args.pilot, args.verify))


if __name__ == "__main__":
    main()
