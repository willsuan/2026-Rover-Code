"""Compare position evidence and false-confirmation costs on every request."""

from __future__ import annotations
import argparse
from pathlib import Path

import numpy as np
from active_grasp.summary import estimate
from optical_release import score as S, reader as R
from rover_replay.records import canonical, digest
from . import trial as T, reader as M

METHODS = ("never", *S.METHODS, *M.METHODS)


def read(row):
    return row["measurements"][T.BLIND] or {}


def in_band(row):
    truth = read(row).get("truth")
    return bool(truth and 4 <= truth["distance_mm"] <= 6)


def force_band(row):
    if read(row).get("force_n") is None:
        return "no_transfer"
    v = T.magnitude(row["scene"]["seed"])
    if v == 0:
        return "zero"
    return "1_to_2" if v < 2 else "2_to_3" if v < 3 else "3_to_4"


def costs(trail):
    return {
        str(c): c * trail["false"].astype(int) + trail["missed"].astype(int)
        for c in M.COSTS
    }


def metrics(rows):
    truth = np.array(
        [bool(read(r).get("truth") and read(r)["truth"]["hit"]) for r in rows], bool
    )
    counts = {}
    traces = {}
    for k in METHODS:
        states = [r["review"]["states"][k] for r in rows]
        counts[k], traces[k] = S.tabulate(states, truth)
        counts[k]["cost"] = {c: int(x.sum()) for c, x in costs(traces[k]).items()}
    result = dict(starts=len(rows), hits=int(truth.sum()), methods=counts)
    return result, traces


def brier(rows):
    estimates = [r for r in rows if r["review"]["position_score"]["table"] is not None]
    if not estimates:
        return None
    true = np.array([read(r)["truth"]["distance_mm"] <= 5 for r in estimates], float)
    point = np.array(
        [r["review"]["states"]["optical"] == "confirmed" for r in estimates], float
    )
    forecasts = {
        k: np.array([r["review"]["position_score"][k] for r in estimates], float)
        for k in M.AXES
    }
    forecasts["optical"] = point
    score = {k: np.square(v - true) for k, v in forecasts.items()}
    return dict(
        available=len(estimates),
        inside=int(true.sum()),
        mean={k: float(x.mean()) for k, x in score.items()},
        shaft_minus={
            k: estimate(score["shaft"] - score[k], percent=False)
            for k in ("table", "optical")
        },
    )


def compare(rows, limits):
    prior = S.compare(rows, T.BLIND, limits)
    group, traces = metrics(rows)
    for k in S.METHODS:
        if any(v != group["methods"][k][j] for j, v in prior["methods"][k].items()):
            raise ValueError("inconsistent blinded decisions")
    contrasts = {}
    against = traces[S.PRIMARY]
    for k in M.METHODS:
        diffs = {
            j: estimate(traces[k][j].astype(int) - against[j].astype(int))
            for j in S.METRICS
        }
        c = str(k.split("_")[-1])
        diffs["cost_per_request"] = estimate(
            costs(traces[k])[c] - costs(against)[c], percent=False
        )
        contrasts[k] = diffs
    near = [r for r in rows if in_band(r)]
    return dict(
        **group,
        transfer=prior["transfer"],
        stop_reasons=prior["stop_reasons"],
        post_contact=prior["post_contact"],
        prior_ledger_verified=prior["prior_ledger_verified"],
        localization=prior["localization"],
        brier_position=brier(rows),
        interval_minus_controls_pp=prior["paired_pp"],
        empirical_minus_interval=contrasts,
        near=dict(**metrics(near)[0], brier_position=brier(near)),
        hidden_force={
            k: metrics([r for r in rows if force_band(r) == k])[0]
            for k in ("no_transfer", "zero", "1_to_2", "2_to_3", "3_to_4")
        },
    )


def report(folder, pilot):
    b = T.O.E.Readers.load()
    limits = R.issued()
    distribution = M.Empirical.issued()
    groups = {}
    keys = {}
    for part in T.SIZES:
        rows, keys[part] = T.load(folder, part, b, pilot, limits, distribution)
        groups[part] = compare(rows, limits)
    return dict(
        format="receiving-mixture-results-v1",
        scope="synthetic",
        approval=False,
        pilot=pilot,
        profile=R.PROFILE,
        residuals=M.RESIDUALS,
        archives=keys,
        groups=groups,
        score=digest(Path(__file__).read_bytes()),
    )


def main():
    p = argparse.ArgumentParser(description=__doc__)
    T.O.arguments(p)
    p.add_argument("output", type=Path)
    a = p.parse_args()
    data = report(a.root, a.pilot)
    key = R.save(a.output, canonical(data) + b"\n", a.verify)
    for k, g in data["groups"].items():
        print(
            k,
            g["starts"],
            g["hits"],
            [
                (m, g["methods"][m]["true"], g["methods"][m]["false"])
                for m in ("jaw", "jaw_prediction", "jaw_interval", "shaft_5")
            ],
        )
    print(key)


if __name__ == "__main__":
    main()
