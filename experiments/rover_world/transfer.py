"""Transfer study. Every network must have excluded the destination recording."""

from __future__ import annotations

import argparse
from dataclasses import replace
from pathlib import Path

import numpy as np
import torch
from rover_replay.records import canonical, seal

from .context import Context, reflected
from .dataset import Query, SOURCES, Windows, load, split
from .kernel import Kernel
from .learning import Dynamics, examples, objective
from .metrics import errors, endpoint_errors, macro, paired
from .predict import Model, rollout


def symmetric(d):
    """Provide mirrored observations to the local system-identification fit."""
    return Windows(
        d.name,
        np.tile(d.row, 2),
        Query(
            np.concatenate([d.query.commands, d.query.commands[..., ::-1]]),
            np.concatenate([d.query.initial, d.query.initial[..., ::-1]]),
        ),
        np.concatenate([d.wheel, d.wheel[..., ::-1]]),
        np.concatenate([d.path, d.path * [1, -1, -1]]),
    )


def heldout_source(model, target):
    available = set(model.context)
    if available != set(SOURCES) - {target}:
        raise ValueError("target must be withheld from pretraining")
    match = [
        src for src in available if src.partition("_")[0] == target.partition("_")[0]
    ]
    if len(match) != 1:
        raise ValueError("paired surface missing")
    return match[0]


def adapt(model, context, data, *, steps, method, seed=581):
    """Fixed CPU budget. Receives only the local prefix, never evaluation rows."""
    source = heldout_source(model, data.name)
    if context.name != source or method not in ("full", "output", "scratch"):
        raise ValueError("transfer context or method")
    if not (1 <= steps <= 500 and np.array_equal(data.row, np.arange(len(data.row)))):
        raise ValueError("transfer budget or nonprefix data")
    torch.manual_seed(seed)
    net = Dynamics(model.state["initial.weight"].shape[1], model.recipe["width"])
    if method != "scratch":
        net.load_state_dict({k: torch.from_numpy(v) for k, v in model.state.items()})
    if method == "output":
        net.initial.requires_grad_(False)
        net.core.requires_grad_(False)
    batch = examples({data.name: context}, {data.name: data}, mirror=True, device="cpu")
    optimizer = torch.optim.AdamW(
        net.parameters(), lr=0.004 if method == "scratch" else 0.0016, weight_decay=0.01
    )
    for _ in range(steps):
        optimizer.zero_grad(set_to_none=True)
        loss = objective(net, batch, path_weight=0.12, wheel_weight=0.35)
        loss.backward()
        torch.nn.utils.clip_grad_norm_(net.parameters(), 1.0, error_if_nonfinite=True)
        optimizer.step()
    return {k: v.detach().numpy().copy() for k, v in net.state_dict().items()}


def predict_pair(params, context, query):
    """Average two continuous pose forecasts after undoing the reflection."""
    straight = rollout(params, context.prepare(query))[0]
    flipped = rollout(params, context.prepare(reflected(query)))[0]
    return 0.5 * (straight + flipped * [1, -1, -1])


def experiment(net, parts, evaluation, groups, steps):
    fit = parts["fit"]
    if not 8 <= groups <= len(fit.row) // 3 or evaluation not in ("dev", "test"):
        raise ValueError("budget or evaluation partition")
    local = fit.take(slice(0, groups * 3))
    source = heldout_source(net, local.name)
    # The local calibration replaces the response fit. Keep the pretraining
    # channel for the same vehicle. No untrained surface embedding is used.
    cfg = Context.fit(symmetric(local))
    context = replace(cfg, name=source)
    params = {
        mode: adapt(net, context, local, steps=steps, method=mode)
        for mode in ("scratch", "output", "full")
    }
    kernel = Kernel.fit(cfg, local)
    d = parts[evaluation]
    q = d.query
    result = dict(
        other_physics=errors(d, net.context[source].nominal.predict(q)),
        other_gru=errors(d, net.predict(source, q)),
        local_physics=errors(d, cfg.nominal.predict(q)),
        local_kernel=endpoint_errors(d, kernel.predict(q)),
        frozen=errors(d, predict_pair(net.state, context, q)),
    )
    result.update(
        {k: errors(d, predict_pair(state, context, q)) for k, state in params.items()}
    )
    return result


def study(folder, models, evaluation, groups):
    all_errors = {}
    pretraining = {}
    steps = 20 if groups == 8 else 60
    for name in SOURCES:
        pretrained = Model.load(models / ("leave-" + name.replace("_", "-")))
        pretraining[name] = pretrained.identity
        result = experiment(
            pretrained, split(load(folder, name)), evaluation, groups, steps
        )
        for mode, err in result.items():
            all_errors.setdefault(mode, {})[name] = err
    return dict(
        scope="offline-surface-transfer",
        partition=evaluation,
        base=pretraining,
        update_steps=steps,
        groups=groups,
        nominal_prefix_seconds=groups * 6,
        scores={k: macro(v) for k, v in all_errors.items()},
        per_recording={
            k: {name: macro({name: e}) for name, e in v.items()}
            for k, v in all_errors.items()
        },
        full_against={
            k: paired(v, all_errors["full"])
            for k, v in all_errors.items()
            if k != "full"
        },
    )


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("folder", type=Path)
    p.add_argument("models", type=Path)
    p.add_argument("output", type=Path)
    p.add_argument("--partition", choices=("dev", "test"), default="dev")
    p.add_argument("--groups", choices=(8, 24, 48), type=int, default=24)
    args = p.parse_args()
    torch.set_num_threads(2)
    torch.use_deterministic_algorithms(True)
    result = study(args.folder, args.models, args.partition, args.groups)
    seal(args.output, canonical(result) + b"\n")
    print(canonical(result["scores"]).decode())


if __name__ == "__main__":
    main()
