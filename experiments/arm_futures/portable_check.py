"""Compare the small numeric scorer with every original held request."""

from __future__ import annotations

import argparse
from pathlib import Path
import numpy as np

from grasp_revisit import recording as R
from rover_replay.records import canonical, seal
from . import bench, decide, learn, models as M, portable, trial


def compare(dataset, reader, policies):
    obs = dataset.observations
    goals = M.requested(obs.state)
    reference = decide.predict(policies, "distilled", obs, goals)
    choices = reference.choice(obs.mask).numpy()
    errors = np.zeros(4)
    counts = dict(requests=choices.size, different=0, held=0)
    times = []
    for i in range(len(choices)):
        n = int(obs.mask[i].sum())
        if not np.array_equal(obs.mask[i].numpy(), np.arange(obs.mask.shape[1]) < n):
            raise ValueError("unordered release candidates")
        state = obs.state[i].numpy()
        history = obs.history[i].numpy()
        commands = obs.actions[i, :n].numpy() * M.UNIT
        for j in range(choices.shape[1]):
            marker = goals[i, j].numpy() * M.UNIT
            pred, t = bench.time_call(
                lambda: reader.rank(state, history, commands, marker)
            )
            counts["different"] += int(
                choices[i, j] != (-1 if pred is None else pred.selected)
            )
            if pred is None:
                counts["held"] += 1
                continue
            if n >= 2:
                times.append(t)
            delta = (
                pred.scores - reference.score[i, j, :n].numpy(),
                pred.terminal_mm - reference.terminal[i, :n].numpy(),
                pred.probabilities - reference.events[i, :n].numpy(),
                pred.drift_mm - reference.drift[i, :n].numpy(),
            )
            errors = np.maximum(errors, [np.abs(x).max() for x in delta])
    fields = ("utility", "terminal_mm", "event_probability", "drift_mm")
    return dict(
        **counts, max_abs_difference=dict(zip(fields, errors.tolist(), strict=True))
    ), times[13:]


def main():
    p = argparse.ArgumentParser(description=__doc__)
    trial.arguments(p)
    p.add_argument("weights", type=Path)
    p.add_argument("output", type=Path)
    p.add_argument("--timing", type=Path)
    a = p.parse_args()
    if a.pilot or (a.verify and a.timing):
        p.error(
            "the small reader is for the full fit and timings require new measurements"
        )
    learn.configure()
    reader = portable.Reader(a.weights.read_bytes())
    b = trial.readers(a)
    policies = learn.Policies.read(Path(__file__).with_name("weights"), b.key)
    report = dict(
        format="array-release-parity-v1",
        scope="synthetic",
        approval=False,
        policies=policies.key,
        packed=portable.SIGNATURE,
        groups={},
    )
    timing = {}
    for part in ("matched", "appearance"):
        dataset = learn.Dataset.read(a.root, part, b)
        metrics, times = compare(dataset, reader, policies)
        report["groups"][part] = dict(archive=dataset.key, **metrics)
        timing[part] = bench.describe(times)
        print(part, metrics)
    if a.timing:
        seal(a.timing, canonical(timing) + b"\n")
        print(timing)
    print(R.save(a.output, canonical(report) + b"\n", a.verify))


if __name__ == "__main__":
    main()
