"""Score the frozen progress warnings without feeding labels into estimators."""

from __future__ import annotations

import argparse
from dataclasses import replace
from pathlib import Path

import numpy as np

from rover_dynamics.scores import distribution, paired
from rover_replay.records import canonical, digest, parse, seal
from . import calibrate, recordings, evidence, flights

FROZEN = "0d1c30b64c7a84f86cd030a1cabac0fae39a75821da2f0dec9378b571c47d93a"
MAIN = ("linear", "reach")
MODES = ("normal", "frozen", "reference")


def parameters(tapes, folder, path):
    data, estimators = calibrate.derive(tapes, folder)
    if digest(data) != FROZEN or path.read_bytes() != data:
        raise ValueError("unrecognized warning calibration")
    return parse(data)["rules"], estimators


def fault(inputs, mode):
    if mode == "normal":
        return inputs
    if mode not in MODES:
        raise ValueError("unknown pose corruption")
    p = inputs.measured.copy()
    at = int(np.flatnonzero(evidence.TIMES == 3000)[0])
    p[:, at + 1 :] = (
        p[:, at : at + 1] if mode == "frozen" else inputs.target[:, at + 1 :]
    )
    return replace(inputs, measured=p)


def decisions(tape, rules, estimators, mode="normal"):
    obs = fault(tape.inputs, mode)
    scores = calibrate.signals(obs, estimators)
    return {
        key: calibrate.alarms(scores[key], rules[key]["threshold"], tape.active)
        for key in (calibrate.METHODS if mode == "normal" else MAIN)
    }


def describe(x):
    return distribution(x) if x.size else None


def categories(labels):
    active = labels["active"]
    good = labels["good"]
    missed = labels["miss"]
    struck = (labels["first_ms"] >= 0) & active
    other = active & ~(good | missed | struck)
    declined = labels["declined"]
    groups = dict(good=good, miss=missed, strike=struck, other=other, declined=declined)
    if (
        any(x.dtype.kind != "b" or x.shape != active.shape for x in groups.values())
        or not (active == ~declined).all()
        or not (sum(v.astype(int) for v in groups.values()) == 1).all()
        or (declined & (labels["end_ms"] != 0)).any()
    ):
        raise ValueError("overlapping or missing drive labels")
    return groups


def outcome(g, labels, time):
    warned = time >= 0
    early = warned & (time <= evidence.END_EARLY)
    if (warned & ((time >= labels["end_ms"]) | g["declined"])).any():
        raise ValueError("warning after observation window")
    lead = labels["first_ms"] - time
    result = {k: int((v & warned).sum()) for k, v in g.items()}
    intermediate = g["other"] & warned
    return dict(
        **result,
        early=int((early & g["miss"]).sum()),
        miss_ms=describe(time[warned & g["miss"]]),
        false_ms=describe(time[warned & g["good"]]),
        other_m=describe(labels["end_m"][intermediate]),
        before_400=int((g["strike"] & warned & (lead >= 400)).sum()),
        lead_ms=describe(lead[warned & g["strike"]]),
    )


def contrast(a, b, use):
    n = int(use.sum())
    gained = int((a & ~b & use).sum())
    lost = int((b & ~a & use).sum())
    delta = None
    if n >= 2:
        pair = paired(dict(rate=a[use]), dict(rate=b[use]))
        delta = pair["candidate_minus_reference"]["rate"]
    return dict(n=n, only_linear=gained, only_reach=lost, delta=delta)


def compare(g, times):
    a, b = (times[name] for name in MAIN)
    return dict(
        early=contrast(
            (a >= 0) & (a <= evidence.END_EARLY),
            (b >= 0) & (b <= evidence.END_EARLY),
            g["miss"],
        ),
        false=contrast(a >= 0, b >= 0, g["good"]),
        other=contrast(a >= 0, b >= 0, g["other"]),
        strike=contrast(a >= 0, b >= 0, g["strike"]),
        difference_ms=describe((a - b)[g["miss"] & (a >= 0) & (b >= 0)]),
    )


def panel(tape, rules, estimators):
    data = {k: decisions(tape, rules, estimators, k) for k in MODES}
    results = {}
    for arm in flights.ARMS:
        ids = tape.labels["arm"] == arm
        labels = {k: v[ids] for k, v in tape.labels.items()}
        if not ids.any() or len(set(labels["index"])) != ids.sum():
            raise ValueError("expected distinct matched courses")
        g = categories(labels)
        records = {m: {k: x[ids] for k, x in z.items()} for m, z in data.items()}
        summary = {
            m: {k: outcome(g, labels, times) for k, times in values.items()}
            for m, values in records.items()
        }
        results[arm] = dict(
            n=int(ids.sum()),
            counts={k: int(v.sum()) for k, v in g.items()},
            linear_minus_reach=compare(g, records["normal"]),
            alarms=digest(
                canonical({k: v.tolist() for k, v in records["normal"].items()})
            ),
            **summary,
        )
    return dict(source=tape.identity, arms=results)


def run(tapes, models, calibration, out, *, verify=False):
    rules, nets = parameters(tapes, models, calibration)
    parts = {k: panel(recordings.read(tapes, k), rules, nets) for k in flights.SIZES}
    info = dict(
        format="progress-evaluation-1",
        scope="synthetic",
        calibration=FROZEN,
        bootstrap=dict(seed=2731, samples=4000),
        parts=parts,
        code=digest(Path(__file__).read_bytes()),
    )
    blob = canonical(info) + b"\n"
    if verify:
        if blob != out.read_bytes():
            raise ValueError("warning scores differ")
    else:
        seal(out, blob)
    return digest(blob)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    for k in ("tapes", "models", "calibration", "out"):
        p.add_argument(k, type=Path)
    p.add_argument("--verify", action="store_true")
    print(run(**vars(p.parse_args())))
