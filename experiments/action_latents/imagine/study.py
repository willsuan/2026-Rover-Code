"""Select the solver and comparator on development, replay on unseen starts."""

from __future__ import annotations
import argparse
from pathlib import Path
import time

import torch
import numpy as np
from rover_replay.records import canonical, parse, digest

from .. import corpus, evaluation
from . import distances, sample, views, learn

PANELS = (
    "test",
    "geometry",
    "lag_grip",
    "masked",
    "blank",
    "wrong_view",
    "gyro_bias",
    "no_wheels",
)
BATCH = 16


def code():
    return {
        name: digest(Path(__file__).with_name(name).read_bytes())
        for name in ("sample.py", "distances.py", "study.py")
    }


def choose(rows):
    if not all(
        v.shape == (len(next(iter(rows.values()))), len(distances.STATS))
        and np.isfinite(v).all()
        for v in rows.values()
    ):
        raise ValueError("score matrix")

    def avg(name):
        return float(rows[name][:, 0].mean(dtype=float))

    comparator = min(sample.SIMPLE, key=avg)
    step = min(sample.STEPS, key=lambda k: avg("flow_" + str(k)))
    return comparator, step


def record(d, y, z, selected, offset):
    """Keep all eight generated possibilities for the same comparison indices."""
    return dict(
        ids=np.arange(offset, offset + len(y), dtype=np.int32),
        history=d["camera"].byte().numpy(),
        measured=y.numpy(),
        predicted_mu=z["mean"][0].round().byte().numpy(),
        projected=z["warp"][0].round().byte().numpy(),
        samples=z[selected].round().byte().numpy(),
    )


@torch.no_grad()
def evaluate(model, source, steps):
    scores = {}
    elapsed = dict(sample=0.0, score=0.0)
    symmetry = {}
    previews = None
    for i in range(0, len(source), BATCH):
        d, y = source.batch(slice(i, i + BATCH))
        noise = sample.shared(i, len(y))
        if i == 0:
            check = {k: v[:2] for k, v in d.items()}
            symmetry = {
                str(k): sample.symmetry(model, check, noise[:, :2], k) for k in steps
            }
        start = time.perf_counter()
        z = sample.predict(model, d, noise, steps=steps)
        elapsed["sample"] += time.perf_counter() - start
        start = time.perf_counter()
        for k, v in z.items():
            scores.setdefault(k, []).append(distances.scores(v, y))
        elapsed["score"] += time.perf_counter() - start
        if i == 0:
            previews = {}
            for k in steps:
                previews[k] = record(
                    {"camera": d["camera"][:8]},
                    y[:8],
                    {name: v[:, :8] for name, v in z.items()},
                    "flow_" + str(k),
                    i,
                )
        del z
    rows = {k: np.concatenate(v) for k, v in scores.items()}
    return rows, symmetry, previews, elapsed


def development(model, meta, root, full):
    data = views.load(root, "dev")
    if full and (
        len(data) != 1024
        or evaluation.source_identity(root, "dev") != data.hashes["source"]
    ):
        raise ValueError("development mismatch")
    if data.hashes != meta["development"]:
        raise ValueError("unmatched generator validation data")
    return data


def validate_choice(choice, identity):
    if (
        choice["format"] != "view-selection-1"
        or not choice["complete"]
        or choice["model"] != identity
        or choice["code"] != code()
        or choice["simple"] not in sample.SIMPLE
        or type(choice["steps"]) is not int
        or choice["steps"] not in sample.STEPS
        or choice["starts"] != 1024
    ):
        raise ValueError("unavailable or changed selection")


def perform(
    root,
    weights,
    out,
    model_id,
    panel,
    *,
    pilot=False,
    unlock=None,
    primary=None,
    video=None,
    verify=False,
):
    learn.setup()
    start = time.perf_counter()
    selected = None
    choice_id = None
    navigation = None
    if panel == "dev":
        if unlock or primary or video:
            raise ValueError("unexpected holdout arguments")
        model, info = learn.read(weights, model_id, full=not pilot)
        data = development(model, info, root, not pilot)
        steps = sample.STEPS
    else:
        if pilot or panel not in PANELS or not (primary and video and unlock):
            raise ValueError("test requires locked generators and navigation models")
        folder = Path(__file__).resolve().parents[1] / "locks"
        navigation = evaluation.Selection.read(folder, primary, video).digest
        raw = (folder / "views.json").read_bytes()
        selected = parse(raw)
        if digest(raw) != unlock or canonical(selected) != raw:
            raise ValueError("changed selection file")
        validate_choice(selected, model_id)
        choice_id = unlock
        model, info = learn.read(weights, model_id)
        part, fault, _ = evaluation.PANELS[panel]
        evaluation.source_identity(root, part)
        data = views.load(root, part, fault)
        steps = (selected["steps"],)
    elapsed = time.perf_counter() - start
    rows, check, previews, cost = evaluate(model, data, steps)
    cost.update(prepare=elapsed)
    evidence = corpus.encode(rows)
    if panel == "dev":
        control, step = choose(rows)
    else:
        control, step = selected["simple"], selected["steps"]
    diagnostic = distances.describe(rows, control, "flow_" + str(step))
    preview = corpus.encode(previews[step])
    summary = canonical(
        dict(
            format="view-performance-1",
            model=model_id,
            code=code(),
            panel=panel,
            pilot=pilot,
            source=data.hashes,
            permutation_max_error=check,
            metrics=digest(evidence),
            preview=digest(preview),
            fields=list(distances.STATS),
            draws=distances.DRAWS,
            selection=choice_id,
            navigation=navigation,
            **diagnostic,
        )
    )
    out.mkdir(parents=True, exist_ok=True)
    for filename, blob in (
        ("summary.json", summary),
        ("metrics.npz", evidence),
        ("preview.npz", preview),
    ):
        corpus.write_once(out / filename, blob, verify)
    if panel == "dev":
        choice = canonical(
            dict(
                format="view-selection-1",
                complete=not pilot,
                model=model_id,
                code=code(),
                starts=len(data),
                simple=control,
                steps=step,
                report=digest(summary),
            )
        )
        corpus.write_once(out / "views.json", choice, verify)
        return digest(choice), cost
    return digest(summary), cost


def main():
    p = argparse.ArgumentParser(description=__doc__)
    for k in ("root", "weights", "out"):
        p.add_argument(k, type=Path)
    p.add_argument("panels", nargs="+", choices=("dev", *PANELS))
    p.add_argument("--model", required=True)
    for k in ("primary", "video", "unlock"):
        p.add_argument("--" + k)
    p.add_argument("--pilot", action="store_true")
    p.add_argument("--verify", action="store_true")
    p.add_argument("--timing", type=Path)
    a = p.parse_args()
    cost = {}
    for panel in a.panels:
        sig, t = perform(
            a.root,
            a.weights,
            a.out / panel,
            a.model,
            panel,
            pilot=a.pilot,
            unlock=a.unlock,
            primary=a.primary,
            video=a.video,
            verify=a.verify,
        )
        cost[panel] = dict(sha256=sig, seconds=t)
        print(panel, sig, t, flush=True)
    if a.timing:
        corpus.write_once(a.timing, canonical(cost), False)


if __name__ == "__main__":
    main()
