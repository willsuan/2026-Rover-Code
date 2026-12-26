"""Recreate a continuous marker trial, including distinct measured releases."""

from __future__ import annotations

import argparse
from pathlib import Path

import numpy as np
import torch
from active_grasp import bundles, demo, sensors
from grasp_revisit import recording as R
from rover_replay.records import canonical

from . import (
    candidates as C,
    command_trial as T,
    continuous as P,
    decide,
    replay,
    trajectory,
    trial,
)
from .models import UNIT


def select(root, b, models, pilot):
    """One large geometry gain, opposing 5 mm decisions and failures, when present."""
    examples = {
        k: []
        for k in (
            "between_templates",
            "inverse_gain",
            "latent_gain",
            "after_departure",
            "interrupted",
            "held",
        )
    }
    for part in ("matched", "appearance"):
        rows, _ = T.load(root, part, b, models, pilot)
        for i, row in enumerate(rows):

            def add(kind, weight):
                examples[kind].append((float(weight), part, i, row))

            if row["status"] != "selected":
                add(row["status"], 0.0)
                continue

            def distance(method):
                result = T.outcome(row, method)
                return result["error_mm"] if result["verified"] else None

            bank, analytic, inverse, latent = (
                distance(k) for k in ("bank", "analytic", "inverse", "latent")
            )
            if bank is not None and analytic is not None and analytic <= 5 < bank:
                add("between_templates", bank - analytic)
            if latent is not None and inverse is not None:
                if inverse <= 5 < latent:
                    add("inverse_gain", latent - inverse)
                if latent <= 5 < inverse:
                    add("latent_gain", inverse - latent)
            if any(not x["verified"] for x in row["rollouts"]):
                add(
                    "after_departure",
                    sum(not T.outcome(row, k)["verified"] for k in P.FLEXIBLE),
                )
    used = set()
    for kind, rows in examples.items():
        for _, part, i, row in sorted(rows, key=lambda v: -v[0]):
            if (part, i) not in used:
                used.add((part, i))
                yield part, i, kind, row
                break


@torch.inference_mode()
def landscape(plan, history, marker_mm, models, choices):
    """Replay the two actual searches and check the reported best score at each stage."""
    obs = P.lift(plan, history)
    basis = C.axes(plan.source)
    local = basis @ marker_mm
    goal = torch.tensor(local, dtype=torch.float32)[None, None] / UNIT
    start = P.project(local - P.center(obs))
    output = {}
    for method in P.SEARCH:
        record = choices[method]
        if not record["checked"]:
            continue
        y = start
        stages = []
        for grid, point_key, score_key in (
            (P.COARSE, "coarse_mm", "coarse_score"),
            (P.FINE, "raw_mm", "refined_score"),
        ):
            commands = P.project(y + grid)
            batch = P.alternative(obs, commands)
            goals = goal.expand(len(batch.state), -1, -1)
            prediction = decide.predict(models.policies, method, batch, goals)
            values = prediction.score[:, 0][batch.mask]
            top = int(values.argmax())
            y = commands[top]
            if (
                y.tolist() != record[point_key]
                or float(values[top]) != record[score_key]
            ):
                raise ValueError("different release search")
            stages.append(
                dict(
                    winner=top,
                    offset_local_mm=commands.tolist(),
                    scores=values.tolist(),
                )
            )
        output[method] = stages
    return output


@torch.inference_mode()
def predictions(plan, history, branches, marker_mm, models):
    """Evaluation diagnostics on the union of frozen commands, before label lookup."""
    basis = C.axes(plan.source)
    obs = P.lift(plan, history)
    action_mm = np.array([d.landing.offset_m for d in branches]) @ basis.T * 1000
    proposed = P.alternative(obs, action_mm)
    q = torch.tensor(basis @ marker_mm, dtype=torch.float32)[None, None] / UNIT
    goals = q.expand(len(proposed.state), -1, -1)
    predictions = {
        k: decide.predict(models.policies, k, proposed, goals)
        for k in ("geometry", "ridge", "latent", "residual", "direct")
    }
    forecasts = trajectory.predict(proposed, models.policies)
    calibrated = models.fused.predict(proposed)
    values = []
    for i in range(len(branches)):
        j, a = divmod(i, C.K)
        terminal = calibrated.terminal_mm[j, a]
        methods = {
            "fused": dict(
                predicted_m=replay.world(terminal, basis),
                radius_mm=float(calibrated.radius_mm[j]),
            )
        }
        for method, result in predictions.items():
            methods[method] = dict(
                score=float(result.score[j, 0, a]),
                predicted_m=replay.world(result.terminal[j, a].numpy(), basis)
                if result.terminal is not None
                else None,
                disagreement_mm=float(result.spread[j, a])
                if result.spread is not None
                else None,
                drift_mm=float(result.drift[j, a])
                if result.drift is not None
                else None,
                events=dict(
                    zip(trial.FIELDS[2:5], result.events[j, a].tolist(), strict=True)
                )
                if result.events is not None
                else None,
            )
        values.append(
            dict(
                forecast_m={k: v[j, a].tolist() for k, v in forecasts.items()},
                predictors=methods,
            )
        )
    return values


def episode(item, run, models, kernel, kind, name, output, verify):
    row = run.row
    data = []
    landscape_data = {}
    if run.prefix:
        history = C.telemetry(run.prefix)
        landscape_data = landscape(
            run.plan, history, np.array(row["marker_mm"]), models, row["choices"]
        )
        data = predictions(
            run.plan, history, run.bank, np.array(row["marker_mm"]), models
        )
    prefix = []
    branches = []
    n = len(run.prefix)
    marker = replay.world(row["marker_mm"], np.eye(2))
    for i, (d, result) in enumerate(zip(run.bank, row["rollouts"], strict=True)):
        trace, impact = demo.replay(item, d, result["transfer"])
        if not i:
            prefix = trace[:n]
        elif result["mechanical"] and prefix != trace[:n]:
            raise ValueError("changed controller observations")
        terminal = None
        if result["verified"]:
            terminal = replay.world(result["xy_mm"], C.axes(d))
            if not np.allclose(
                terminal[:2], trace[-1]["load_m"][:2], atol=1.0e-9, rtol=0
            ):
                raise ValueError("different executed endpoint")
            distance = 1000 * np.linalg.norm(np.subtract(terminal[:2], marker[:2]))
            if abs(distance - result["error_mm"]) > 1e-7:
                raise ValueError("different measured marker")
        methods = [k for k, v in row["choices"].items() if v["index"] == i]
        branches.append(
            dict(
                **result,
                **(data[i] if data else dict(forecast_m={}, predictors={})),
                methods=methods,
                trace=trace[n:],
                impact=impact,
                terminal_m=terminal,
            )
        )
    for entry, raw in zip(prefix, run.prefix, strict=True):
        if len(raw) == 16:
            entry["jaw_effort_n"] = raw[13:15]
            entry["trim_m"] = raw[15]
    frames = run.plan.source.frames
    spec, rgb, z = run.camera
    changed = sensors.perturb(item, z, demo.DRIFT_DEG) if frames == 9 else None
    views = demo.views(
        output,
        name,
        R.prepare(spec, rgb, z),
        frames,
        rgb,
        z,
        kernel,
        verify,
        shifted=changed,
    )
    doc = dict(
        format="continuous-release-example-v1",
        scope="synthetic",
        approval=False,
        id=name,
        kind=kind,
        scene=row["scene"],
        status=row["status"],
        policy=models.key,
        proposal=row["proposal"],
        capture=row["capture"],
        frames_per_camera=frames,
        views=views,
        marker_m=marker,
        marker_radius_m=0.005,
        release_axes=row.get("axes"),
        searches=landscape_data,
        choices=row["choices"],
        prefix=prefix,
        prefix_sha256=row.get("prefix"),
        forecast_steps=list(trajectory.STEPS),
        rollouts=branches,
        axial_unit_m=0.000025,
        axial_missing=0,
        **demo.frame(item),
    )
    file = name + ".json"
    key = R.save(output / file, canonical(doc) + b"\n", verify)
    return dict(id=name, kind=kind, file=file, sha256=key)


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("output", type=Path)
    p.add_argument("--archive", type=Path)
    p.add_argument("--part", choices=("matched", "appearance"))
    p.add_argument("--index", type=int)
    prior = bundles.ROOT.parent
    p.add_argument("--thresholds", type=Path, default=prior / "confirmation.json")
    p.add_argument("--offsets", type=Path, default=prior / "offsets.json")
    p.add_argument("--policies", type=Path, default=Path(__file__).with_name("weights"))
    p.add_argument("--pilot", action="store_true")
    p.add_argument("--verify", action="store_true")
    a = p.parse_args()
    b, models = T.read(a)
    if a.archive and a.part is None and a.index is None:
        cases = select(a.archive, b, models, a.pilot)
    elif a.archive is None and a.part and a.index is not None:
        cases = [(a.part, a.index, "requested", None)]
    else:
        p.error("specify --archive or both --part and --index")
    entries = []
    for part, i, kind, row in cases:
        item = T.fixture(part, i, a.pilot)
        run = T.execute(i, item, b, models)
        T.validate_row(run.row)
        if row is not None and canonical(row) != canonical(run.row):
            raise ValueError("different rerun of continuous marker")
        name = f"marker-{part}-{i}"
        entry = episode(
            item, run, models, b.bundle.model, kind, name, a.output, a.verify
        )
        entries.append(entry)
        print(entry, flush=True)
    if not entries:
        raise ValueError("no continuous marker examples")
    index = dict(
        format="continuous-release-examples-v1", scope="synthetic", episodes=entries
    )
    print(R.save(a.output / "index.json", canonical(index) + b"\n", a.verify))


if __name__ == "__main__":
    main()
