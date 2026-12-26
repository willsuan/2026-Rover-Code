"""Audit a shared simulated lift and all its measured release alternatives."""

from __future__ import annotations

import argparse
from pathlib import Path
import cv2 as cv
import numpy as np
from active_grasp import calibrate, demo, sensors
from grasp_revisit import recording as R
from rover_replay.records import canonical, digest
from . import candidates as C, decide, learn, models as M, score, trajectory, trial

DISPLAY = ("geometry", "ridge", "direct", "latent", "residual", "distilled")


def examples(root, b, policies, pilot):
    """First gain, regression, disagreement and adverse example if present."""
    used = set()
    for part in ("matched", "appearance"):
        dataset = learn.Dataset.read(root, part, b, pilot)
        obs = dataset.observations
        goals = M.requested(obs.state)
        choices = {k: decide.select(policies, k, obs, goals).numpy() for k in DISPLAY}
        success = {
            k: score.event_rates(dataset.rows, x, goals.numpy() * M.UNIT)[0]["within_5"]
            for k, x in choices.items()
        }
        for i, row in enumerate(dataset.rows):
            if row["prefix"] is None:
                if row["rollouts"] and (
                    row["rollouts"][0]["lost"]
                    or row["rollouts"][0]["unintended_contact"]
                ):
                    tag = "early_failure"
                    j = 0
                else:
                    continue
            else:
                base = success["geometry"][i]
                direct = success["direct"][i]
                latent = success["latent"][i]
                tests = dict(
                    gain=~base & (direct | latent),
                    regression=base & (~direct | ~latent),
                    disagreement=choices["direct"][i] != choices["latent"][i],
                    alternatives=np.full(len(base), len(row["rollouts"]) > 1),
                )
                chosen = next(
                    (
                        (name, np.flatnonzero(mask))
                        for name, mask in tests.items()
                        if name not in used and mask.any()
                    ),
                    None,
                )
                if chosen is None:
                    continue
                tag, markers = chosen
                j = int(markers[0])
            if tag not in used:
                used.add(tag)
                yield (
                    part,
                    i,
                    j,
                    tag,
                    row,
                    obs.select(slice(i, i + 1)),
                    {k: int(x[i, j]) for k, x in choices.items()},
                )


def world(local_mm, basis):
    xy = np.array(C.DESTINATION[:2]) + np.asarray(local_mm) @ basis * 0.001
    return [*map(float, xy), C.DESTINATION[2]]


def forecast(policies, obs, goal, method, basis, expected):
    p = decide.predict(policies, method, obs, goal)
    return ranked(p, obs, basis, expected)


def ranked(p, obs, basis, expected):
    slot = int(p.choice(obs.mask).item())
    if slot != expected:
        raise ValueError("different replay choice")
    if slot < 0:
        return dict(selected=None, values=[])
    values = []
    for i in np.flatnonzero(obs.mask[0].numpy()):
        values.append(
            dict(
                score=float(p.score[0, 0, i]),
                predicted_m=world(p.terminal[0, i].numpy(), basis)
                if p.terminal is not None
                else None,
                disagreement_mm=float(p.spread[0, i]) if p.spread is not None else None,
                drift_mm=float(p.drift[0, i]) if p.drift is not None else None,
                events=dict(
                    zip(trial.FIELDS[2:5], p.events[0, i].tolist(), strict=True)
                )
                if p.events is not None
                else None,
            )
        )
    return dict(selected=slot, values=values)


def episode(folder, b, policies, pilot, case, verify, *, correction=None):
    part, i, j, tag, row, obs, choices = case
    item = trial.fixture(part, i, pilot)
    name = f"release-{part}-{i}"
    spec, rgb, z = calibrate.unpack(item)
    plan = C.propose(spec, rgb, z, b)
    d = plan.source
    basis = C.axes(d) if d.proposed else np.eye(2)
    goals = M.requested(obs.state)
    marker = world(M.MARKERS[j], np.eye(2))
    ranking = {
        k: forecast(policies, obs, goals[:, j : j + 1], k, basis, choices[k])
        for k in DISPLAY
    }
    if correction is not None:
        models, identity = correction
        for k, model in models.items():
            offset = model.predict(obs)
            p = offset.rank(goals[:, j : j + 1])
            extra = ranked(p, obs, basis, choices[k])
            if extra["selected"] is not None:
                extra.update(
                    local_offset_mm=offset.offset_mm[0].tolist(),
                    world_offset_mm=(offset.offset_mm[0] @ basis).tolist(),
                    radius_mm=float(offset.radius_mm[0]),
                    fixed_radius_mm=model.constant_mm,
                )
            ranking[k] = dict(**extra, correction=identity)
    paths = trajectory.predict(obs, policies) if obs.mask.any() else {}
    # The planner has already returned each choice. Only the following
    # section can access the simulated bodies, truth or episode outcomes.
    prefix, actual = trial.execute(item, plan)
    key = digest(canonical(prefix)) if prefix else None
    if (
        row["prefix"] != key
        or row["rollouts"] != actual
        or row["capture"] != digest(canonical(spec))
        or row["proposal"] != R.describe(d)
    ):
        raise ValueError("different physical episode")
    observed = M.Observations.from_arrays(
        plan.state[None],
        plan.images[None],
        (C.telemetry(prefix) if prefix else np.zeros(C.HISTORY, np.float32))[None],
        plan.actions[None],
        np.arange(C.K)[None] < (len(plan.bank) if prefix else 0),
    )
    for feature in trial.FEATURES:
        if not np.array_equal(
            getattr(obs, feature).numpy(), getattr(observed, feature).numpy()
        ):
            raise ValueError("changed policy input " + feature)
    history = []
    records = []
    for k, out in enumerate(actual):
        trace, hit = demo.replay(item, plan.bank[k], out["transfer"])
        if k == 0:
            history = trace[: len(prefix)]
        elif out["mechanical"] and history != trace[: len(prefix)]:
            raise ValueError("different instrumented prefix")
        terminal = world(out["xy_mm"], basis) if out["verified"] else None
        error = None
        if terminal:
            if not np.allclose(
                trace[-1]["load_m"][:2], terminal[:2], rtol=0, atol=1.0e-9
            ):
                raise ValueError("different terminal center")
            error = 1000 * float(np.linalg.norm(np.subtract(terminal[:2], marker[:2])))
        records.append(
            dict(
                **out,
                forecast_m={label: x[0, k].tolist() for label, x in paths.items()},
                terminal_m=terminal,
                error_mm=error,
                impact=hit,
                trace=trace[len(prefix) :],
            )
        )
    for sample, raw in zip(history, prefix, strict=True):
        if len(raw) == 16:
            sample["jaw_effort_n"] = raw[13:15]
            sample["trim_m"] = raw[15]
    record = R.prepare(spec, rgb, z)
    shifted = sensors.perturb(item, z, demo.DRIFT_DEG) if d.frames == 9 else None
    views = demo.views(
        folder, name, record, d.frames, rgb, z, b.bundle.model, verify, shifted=shifted
    )
    doc = dict(
        format="counterfactual-release-example-v1",
        scope="synthetic",
        approval=False,
        id=name,
        kind=tag,
        scene=row["scene"],
        marker_m=marker,
        goal_index=j,
        marker_radius_m=0.005,
        frames_per_camera=d.frames,
        views=views,
        capture=row["capture"],
        proposal=row["proposal"],
        policy=policies.key,
        prefix=history,
        prefix_sha256=key,
        rankings=ranking,
        forecast_steps=list(trajectory.STEPS),
        rollouts=records,
        axial_unit_m=0.000025,
        axial_missing=0,
        **demo.frame(item),
    )
    path = folder / (name + ".json")
    sha = R.save(path, canonical(doc) + b"\n", verify)
    return dict(id=name, file=path.name, kind=tag, sha256=sha)


def publish(output, entries, verify):
    if not entries:
        raise ValueError("no illustrative release")
    doc = dict(format="counterfactual-release-v1", scope="synthetic", episodes=entries)
    return R.save(output / "index.json", canonical(doc) + b"\n", verify)


def main():
    p = argparse.ArgumentParser(description=__doc__)
    trial.arguments(p)
    p.add_argument("policies", type=Path)
    p.add_argument("output", type=Path)
    a = p.parse_args()
    learn.configure()
    b = trial.readers(a)
    cv.setNumThreads(0)
    policies = learn.Policies.read(a.policies, b.key, a.pilot)
    entries = []
    for case in examples(a.root, b, policies, a.pilot):
        entry = episode(a.output, b, policies, a.pilot, case, a.verify)
        print(entry, flush=True)
        entries.append(entry)
    print(publish(a.output, entries, a.verify))


if __name__ == "__main__":
    main()
