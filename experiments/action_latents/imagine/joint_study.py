"""Score calibrated simulated clip distributions with shared sibling noise."""

from __future__ import annotations

import argparse
from pathlib import Path
import time

import numpy as np
import torch

from rover_replay.records import canonical, digest, parse

from .. import corpus, evaluation
from . import distances, joint, joint_train, sample, study, views

NAMES = ("mean", "flow_8", "gaussian", "covariance", "local", "combined", "pooled")
FIELDS = (*distances.STATS, "brightness_crps", "saturated")
PROPOSAL = "combined"
REFERENCES = ("gaussian", "flow_8")


def code():
    return {
        **study.code(),
        **joint_train.code(),
        "joint_study.py": digest(Path(__file__).read_bytes()),
    }


def crps(levels, actual):
    """Unbiased ensemble score for a scalar, before reducing over siblings and time."""
    n = len(levels)
    if n < 1 or levels.shape[1:] != actual.shape or not levels.is_floating_point():
        raise ValueError("brightness series dimensions")
    error = (levels - actual).abs().mean(0)
    if n == 1:
        return error
    # For sorted u, sum_{i<j} |u_i-u_j| = sum_i (2*i + 1 - n) u_i.
    ranks = torch.arange(n, device=levels.device, dtype=levels.dtype)
    coefficient = (2 * ranks + 1 - n).view(n, *([1] * actual.ndim))
    # Center first to avoid large cancellation for nearly identical images.
    ordered = levels.sort(dim=0).values
    spread = ((ordered - ordered[:1]) * coefficient).sum(0) / (n * (n - 1))
    return error - spread


def scores(prediction, target):
    original = distances.scores(prediction, target)
    brightness = prediction.mean((-3, -2, -1))
    actual = target.to(prediction).mean((-3, -2, -1))
    trajectory = crps(brightness.double(), actual.double()).mean((-1, -2))
    saturated = (
        ((prediction == 0) | (prediction == 255)).float().mean((0, 2, 3, 4, 5, 6))
    )
    return np.column_stack(
        (original, trajectory.cpu().numpy(), saturated.cpu().numpy())
    )


@torch.no_grad()
def predict(base, model, d, noise):
    controls = sample.predict(base, d, noise, steps=(8,), controls=False)
    values = joint.sample_variants(base, model, d, noise)
    if not torch.equal(values["gaussian"], controls["gaussian"]):
        raise ValueError("changed Gaussian control")
    flat = joint.sample_variants(base, model, sample.pooled(d), noise)["combined"]
    disagreement = (flat - flat[:, :, :1]).abs().max()
    if not torch.isfinite(disagreement) or disagreement > 0.002:
        raise ValueError("pooled requests differ")
    # Use the first identical request for all seven. Roundoff should never
    # grant a different ranking to this exchangeability control.
    return dict(
        mean=controls["mean"],
        flow_8=controls["flow_8"],
        **values,
        pooled=flat[:, :, :1].expand_as(flat),
    )


def symmetry(base, model, d, noise, original):
    order = [5, 4, 3, 6, 0, 2, 1]
    swapped = {k: v[:, order] if k in sample.ACTION else v for k, v in d.items()}
    values = predict(base, model, swapped, noise)
    errors = {
        key: float((val[:, :, order] - values[key]).abs().max())
        for key, val in original.items()
    }
    if not np.isfinite(list(errors.values())).all() or max(errors.values()) > 0.002:
        raise ValueError("candidate permutation changes prediction")
    return errors


def describe(rows, *, eligible):
    if set(rows) != set(NAMES):
        raise ValueError("missing camera control")
    n = len(rows[PROPOSAL])
    table = {}
    for key, matrix in rows.items():
        if matrix.shape != (n, len(FIELDS)) or not np.isfinite(matrix).all():
            raise ValueError("incomplete camera rows")
        table[key] = dict(
            zip(FIELDS, map(float, matrix.mean(0, dtype=float)), strict=True)
        )
        table[key]["p95_energy"] = float(np.quantile(matrix[:, 0], 0.95))

    forecast = rows[PROPOSAL]
    pairs = {}
    for ref in (*REFERENCES, "local", "covariance", "pooled", "mean"):
        pairs[ref] = {}
        for field in ("energy", "brightness_crps"):
            pos = FIELDS.index(field)
            pairs[ref][field] = distances.improve(rows[ref][:, pos], forecast[:, pos])
    other = distances.improve(forecast[:, 1], forecast[:, 0])
    chosen = table[PROPOSAL]
    checks = {
        f"{ref}_{field}": pairs[ref][field]["low"] > 0
        for ref in REFERENCES
        for field in ("energy", "brightness_crps")
    }
    checks.update(
        shifted=other["low"] > 0,
        enclosed=abs(chosen["inside"] - 7 / 9) <= 0.05,
        retrieval=chosen["retrieval"] >= table["gaussian"]["retrieval"] - 0.01,
    )
    return dict(
        n=n,
        methods=table,
        vs_other=other,
        gains=pairs,
        checks=checks,
        passes=all(checks.values()) if eligible else None,
    )


@torch.no_grad()
def evaluate(base, model, source):
    rows = {k: [] for k in NAMES}
    check = None
    preview = None
    elapsed = dict(sample=0.0, score=0.0)
    for i in range(0, len(source), study.BATCH):
        d, y = source.batch(slice(i, i + study.BATCH))
        noise = sample.shared(i, len(y))
        t = time.perf_counter()
        z = predict(base, model, d, noise)
        elapsed["sample"] += time.perf_counter() - t
        if i == 0:
            check = symmetry(base, model, d, noise, z)
            preview = study.record(
                {"camera": d["camera"][:8]},
                y[:8],
                {
                    "mean": z["mean"][:, :8],
                    "warp": d["warp"][None, :8],
                    PROPOSAL: z[PROPOSAL][:, :8],
                },
                PROPOSAL,
                0,
            )
            preview.update(
                {name: z[name][:, :8].round().byte().numpy() for name in REFERENCES}
            )
        t = time.perf_counter()
        for name, value in z.items():
            rows[name].append(scores(value, y))
        elapsed["score"] += time.perf_counter() - t
        del z, value
    if check is None:
        raise ValueError("empty evaluation")
    return {k: np.concatenate(v) for k, v in rows.items()}, check, preview, elapsed


def read_lock(path, expected):
    raw = path.read_bytes()
    value = parse(raw)
    if (
        not isinstance(value, dict)
        or digest(raw) != expected
        or canonical(value) != raw
    ):
        raise ValueError("changed camera lock")
    return value


def decision(model, report, pilot, starts):
    return dict(
        format="view-coherence-selection-1",
        model=model,
        parent=joint_train.SELECTION,
        complete=not pilot,
        starts=starts,
        proposal=PROPOSAL,
        report=report,
        code=code(),
    )


def validate_choice(choice, expected):
    report = choice.get("report")
    if (
        not isinstance(report, str)
        or len(report) != 64
        or any(c not in "0123456789abcdef" for c in report)
        or choice != decision(expected, report, False, 1024)
    ):
        raise ValueError("invalid camera coherence decision")


def perform(
    root,
    parent,
    weights,
    out,
    expected,
    panel,
    *,
    pilot=False,
    primary=None,
    video=None,
    unlock=None,
    verify=False,
):
    joint_train.setup()
    t = time.perf_counter()
    folder = Path(__file__).resolve().parents[1] / "locks"
    if not pilot:
        choice = read_lock(folder / "views.json", joint_train.SELECTION)
        study.validate_choice(choice, joint_train.PARENT)
        if choice["simple"] != "gaussian" or choice["steps"] != 8:
            raise ValueError("wrong comparison")
    navigation = None
    if panel == "dev":
        if any(s is not None for s in (primary, video, unlock)):
            raise ValueError("unexpected reserved panel arguments")
    else:
        if pilot or panel not in study.PANELS or not (primary and video and unlock):
            raise ValueError(
                "reserved panel requires both navigation locks and a camera decision"
            )
        navigation = evaluation.Selection.read(folder, primary, video).digest
        validate_choice(read_lock(folder / "joint.json", unlock), expected)
    base, model, info = joint_train.read(parent, weights, expected, pilot=pilot)
    if panel == "dev":
        data = study.development(base, info, root, not pilot)
    else:
        part, fault, _ = evaluation.PANELS[panel]
        identity = evaluation.source_identity(root, part)
        data = views.load(root, part, fault)
        if data.hashes["source"] != identity:
            raise ValueError("changed source")
    prep = time.perf_counter() - t
    rows, check, preview, cost = evaluate(base, model, data)
    cost.update(prepare=prep)
    evidence = corpus.encode(rows)
    example = corpus.encode(preview)
    summary = canonical(
        dict(
            format="view-coherence-1",
            model=expected,
            code=code(),
            panel=panel,
            pilot=pilot,
            source=data.hashes,
            permutation_max_error=check,
            metrics=digest(evidence),
            preview=digest(example),
            fields=list(FIELDS),
            draws=distances.DRAWS,
            selection=unlock,
            navigation=navigation,
            proposal=PROPOSAL,
            **describe(rows, eligible=panel == "test" and not pilot),
        )
    )
    out.mkdir(parents=True, exist_ok=True)
    for name, blob in (
        ("metrics.npz", evidence),
        ("preview.npz", example),
        ("summary.json", summary),
    ):
        corpus.write_once(out / name, blob, verify)
    if panel == "dev":
        frozen = canonical(decision(expected, digest(summary), pilot, len(data)))
        corpus.write_once(out / "joint.json", frozen, verify)
        return digest(frozen), cost
    return digest(summary), cost


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ("root", "parent", "weights", "out"):
        parser.add_argument(name, type=Path)
    parser.add_argument("panels", nargs="+", choices=("dev", *study.PANELS))
    parser.add_argument("--model", required=True)
    for name in ("primary", "video", "unlock"):
        parser.add_argument("--" + name)
    parser.add_argument("--pilot", action="store_true")
    parser.add_argument("--verify", action="store_true")
    parser.add_argument("--timing", type=Path)
    a = parser.parse_args()
    timings = {}
    for panel in a.panels:
        key, cost = perform(
            a.root,
            a.parent,
            a.weights,
            a.out / panel,
            a.model,
            panel,
            pilot=a.pilot,
            primary=a.primary,
            video=a.video,
            unlock=a.unlock,
            verify=a.verify,
        )
        timings[panel] = dict(sha256=key, seconds=cost)
        print(panel, key, cost, flush=True)
    if a.timing:
        corpus.write_once(a.timing, canonical(timings), False)


if __name__ == "__main__":
    main()
