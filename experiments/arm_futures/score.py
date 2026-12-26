"""Independent episode scoring and whole-start contrasts for release policies."""

from __future__ import annotations

import argparse
from collections import Counter
from dataclasses import replace
from pathlib import Path
import numpy as np
import torch
from active_grasp import summary
from grasp_revisit import recording as R
from rover_replay.records import canonical, digest
from . import decide, learn, models as M, trajectory, trial


def event_rates(rows, selected, goals):
    """Charge every marker at a start for any pre-branch failure."""
    shape = selected.shape
    keys = ("verified", "unintended_contact", "lost", "holds", "mechanical_refusal")
    events = {k: np.zeros(shape, bool) for k in keys}
    error = np.full(shape, np.nan)
    for i, row in enumerate(rows):
        options = row["rollouts"]
        for j, choice in enumerate(selected[i]):
            if (choice >= 0) != (row["prefix"] is not None) or not -1 <= choice < len(
                options
            ):
                raise ValueError("invalid pre-branch choice")
            if not options:
                events["holds"][i, j] = True
                continue
            d = options[max(0, choice)]
            for k in keys[:3]:
                events[k][i, j] = d[k]
            events["mechanical_refusal"][i, j] = not d["mechanical"]
            if d["verified"]:
                error[i, j] = np.linalg.norm(d["xy_mm"] - goals[i, j])
    for k in (5, 10):
        events["within_" + str(k)] = error <= k
    events["other_failure"] = ~np.logical_or.reduce([events[k] for k in keys])
    return events, error


def stats(events, error, selected):
    z = error[np.isfinite(error)]
    return dict(
        **{k: int(v.sum()) for k, v in events.items()},
        p50_mm=float(np.median(z)) if len(z) else None,
        p95_mm=float(np.quantile(z, 0.95)) if len(z) else None,
        mean_mm=float(z.mean()) if len(z) else None,
        different_from_first=int((selected > 0).sum()),
        marker_sensitive_starts=int((selected.min(1) != selected.max(1)).sum()),
        by_marker=events["within_5"].sum(0).tolist(),
    )


def contrast(a, b):
    # A marker is a different request on the same physical start. Never
    # bootstrap individual markers or candidate actions as independent trials.
    out = {}
    for k in ("within_5", "within_10", "verified", "unintended_contact", "lost"):
        x = a[k].astype(float) - b[k]
        out[k] = dict(
            **summary.estimate(x.mean(1)),
            gains=int((x > 0).sum()),
            regressions=int((x < 0).sum()),
        )
    return out


def reliability(probability, labels):
    p = probability.astype(np.float64)
    buckets = np.minimum((p * 5).astype(int), 4)
    gap = sum(
        abs((p[buckets == i] - labels[buckets == i]).sum()) for i in range(5)
    ) / len(p)
    return dict(
        n=len(p),
        observed=int(labels.sum()),
        estimate=float(p.mean()),
        brier=float(np.square(p - labels).mean()),
        ece5=float(gap),
    )


def prediction_stats(pred, dataset):
    truth = dataset.outcomes.numpy()
    mask = dataset.observations.mask.numpy()
    success = (truth[..., 2] > 0.5) & mask
    values = {}
    if pred.events is not None and mask.any():
        values["risk"] = {
            k: reliability(pred.events.numpy()[mask][:, i], truth[mask][:, i + 2])
            for i, k in enumerate(trial.FIELDS[2:5])
        }
        moving = mask & (truth[..., 6] > 0.5)
        err = pred.drift.numpy()[moving] - truth[moving][:, 5] * 5.0
        values["drift_n"] = int(moving.sum())
        values["drift_mae_mm"] = float(np.abs(err).mean()) if len(err) else None
    if pred.terminal is None or not success.any():
        return values
    diff = pred.terminal.numpy() - truth[..., :2] * M.UNIT
    error = np.linalg.norm(diff[success], axis=1)
    values["endpoint"] = dict(
        n=len(error), mae_mm=float(error.mean()), p95_mm=float(np.quantile(error, 0.95))
    )
    # For any two verified actions from the same lift, subtracting their
    # position errors gives the error on the predicted action consequence.
    pair = np.triu(success[:, :, None] & success[:, None, :], k=1)
    residual = diff[:, :, None, :] - diff[:, None, :, :]
    if pair.any():
        values["change"] = dict(
            n=int(pair.sum()),
            starts=int(pair.any((1, 2)).sum()),
            rmse_mm=float(np.sqrt(np.square(residual[pair]).sum(-1).mean())),
        )
    if pred.spread is not None:
        order = np.argsort(pred.spread.numpy()[success])
        q = max(1, len(order) // 4)
        values["ensemble"] = dict(
            count=q,
            low_mae_mm=float(error[order[:q]].mean()),
            high_mae_mm=float(error[order[-q:]].mean()),
        )
    return values


def upper_bound(dataset, goals):
    """For interpretation only. These labels are hidden during selection."""
    y = dataset.outcomes.numpy()
    valid = (y[..., 2] > 0.5) & dataset.observations.mask.numpy()
    error = np.linalg.norm(goals[:, :, None, :] - y[:, None, :, :2] * M.UNIT, axis=-1)
    return {
        "within_" + str(m): int(((error <= m) & valid[:, None, :]).any(-1).sum())
        for m in (5, 10)
    }


def misalign(obs):
    """Cycle all available commands at each start without changing feasibility."""
    n = obs.mask.sum(1).clamp_min(1)
    columns = torch.arange(obs.mask.shape[1])
    source = (columns[None, :] + 1) % n[:, None]
    order = torch.where(obs.mask, source, columns[None, :])
    shifted = torch.gather(obs.actions, 1, order[..., None].expand_as(obs.actions))
    return replace(obs, actions=shifted)


def adverse(rows, a, b):
    out = []
    for key in ("unintended_contact", "lost", "mechanical_refusal"):
        for i in np.flatnonzero((a[key] != b[key]).any(1)):
            out.append(
                dict(
                    scene=rows[i]["scene"]["seed"],
                    event=key,
                    new=np.flatnonzero(a[key][i] & ~b[key][i]).tolist(),
                    prevented=np.flatnonzero(b[key][i] & ~a[key][i]).tolist(),
                )
            )
    return out


@torch.inference_mode()
def evaluate(dataset, nets):
    obs = dataset.observations
    requested = M.requested(obs.state)
    goals = requested.numpy() * M.UNIT
    options = obs.mask.sum(1)
    output = {}
    events = {}
    choices = {}
    for method in decide.METHODS:
        pred = decide.predict(nets, method, obs, requested)
        choice = pred.choice(obs.mask).numpy()
        record, error = event_rates(dataset.rows, choice, goals)
        events[method] = record
        choices[method] = choice
        output[method] = dict(
            **stats(record, error, choice), prediction=prediction_stats(pred, dataset)
        )
    paired = {
        new + "_minus_" + old: contrast(events[new], events[old])
        for new, old in (
            ("geometry", "first"),
            ("direct", "geometry"),
            ("latent", "geometry"),
            ("direct", "latent"),
            ("residual", "geometry"),
            ("ridge", "geometry"),
            ("latent", "residual"),
            ("latent", "ridge"),
            ("latent_single", "no_metric"),
            ("latent_single", "no_image"),
            ("latent_single", "no_history"),
            ("latent", "latent_single"),
            ("direct", "direct_single"),
            ("residual", "residual_single"),
            ("distilled", "latent"),
            ("distilled", "geometry"),
        )
    }

    def stress(altered):
        out = {}
        for k in ("direct", "latent", "residual", "geometry", "distilled"):
            p = decide.select(nets, k, altered, requested).numpy()
            v, err = event_rates(dataset.rows, p, goals)
            out[k] = dict(changed=int((p != choices[k]).sum()), **stats(v, err, p))
        return out

    active = int((options > 0).sum())
    attempts = [d for r in dataset.rows for d in r["rollouts"]]
    early = [
        r["rollouts"][0] for r in dataset.rows if r["rollouts"] and r["prefix"] is None
    ]
    return dict(
        starts=len(dataset.rows),
        requests=int(goals.shape[0] * goals.shape[1]),
        holds=sum(not r["proposal"]["proposed"] for r in dataset.rows),
        before_branch=dict(
            total=len(early),
            reasons=dict(Counter(v["reason"] for v in early)),
            **{k: sum(v[k] for v in early) for k in ("unintended_contact", "lost")},
        ),
        lifted=active,
        multiple=int((options > 1).sum()),
        rollouts=len(attempts),
        attempts=dict(
            mechanical_refusal=sum(not v["mechanical"] for v in attempts),
            **{
                k: sum(v[k] for v in attempts)
                for k in ("verified", "unintended_contact", "lost")
            },
        ),
        commands=int(options.sum()),
        wrong_tool=sum(r["wrong_tool"] for r in dataset.rows),
        methods=output,
        trajectory=trajectory.evaluate(dataset, nets),
        paired_pp=paired,
        vs_geometry={
            k: adverse(dataset.rows, v, events["geometry"]) for k, v in events.items()
        },
        upper_bound=upper_bound(dataset, goals),
        different_from_latent={
            k: int((v != choices["latent"]).sum()) for k, v in choices.items()
        },
        masked_history=stress(replace(obs, history=torch.zeros_like(obs.history))),
        misaligned_actions=stress(misalign(obs)),
    )


@torch.inference_mode()
def embeddings(nets):
    coords = torch.linspace(-1.0, 1.0, 9)
    grid = torch.cartesian_prod(coords, coords)
    result = {}
    for k in M.LATENT:
        values = []
        for model in nets.models[k]:
            z = model.target(grid)
            size = torch.pdist(z).mean() / torch.pdist(grid).mean()
            v = torch.linalg.svdvals(z - z.mean(0)).square()
            fractions = v / v.sum().clamp_min(1.0e-9)
            rank = torch.exp(-(fractions * fractions.clamp_min(1.0e-9).log()).sum())
            values.append(
                dict(relative_distance=float(size), effective_rank=float(rank))
            )
        result[k] = values
    return result


def run(root, policies, b, pilot=False):
    keys = {}
    groups = {}
    for part in ("matched", "appearance", "negative"):
        data = learn.Dataset.read(root, part, b, pilot)
        if data.key in (policies.meta["training"], policies.meta["development"]):
            raise ValueError("held-out identity")
        keys[part] = data.key
        if part == "negative":
            if any(r["rollouts"] for r in data.rows):
                raise ValueError("non-target motion")
            groups[part] = dict(
                n=len(data.rows), wrong_tool=sum(r["wrong_tool"] for r in data.rows)
            )
            continue
        groups[part] = evaluate(data, policies)
        print(
            part,
            {
                k: [
                    d[j]
                    for j in (
                        "within_5",
                        "within_10",
                        "verified",
                        "unintended_contact",
                        "lost",
                    )
                ]
                for k, d in groups[part]["methods"].items()
            },
        )
    return dict(
        format="paired-release-score-v1",
        scope="synthetic",
        pilot=pilot,
        policies=policies.key,
        archives=keys,
        markers_mm=M.MARKERS.tolist(),
        groups=groups,
        embedding=embeddings(policies),
        scorer=digest(Path(__file__).read_bytes()),
        review=digest(Path(decide.__file__).read_bytes()),
    )


def main():
    p = argparse.ArgumentParser(description=__doc__)
    trial.arguments(p)
    p.add_argument("policies", type=Path)
    p.add_argument("output", type=Path)
    a = p.parse_args()
    learn.configure()
    b = trial.readers(a)
    models = learn.Policies.read(a.policies, b.key, a.pilot)
    doc = run(a.root, models, b, a.pilot)
    print(R.save(a.output, canonical(doc) + b"\n", a.verify))


if __name__ == "__main__":
    main()
