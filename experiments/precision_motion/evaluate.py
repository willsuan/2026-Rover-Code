"""Measure sealed observers on disjoint drives. Keep all views and all positions."""

from __future__ import annotations

import argparse
from collections import Counter
import io
from pathlib import Path

import numpy as np

from keyframe_motion import cohort, profile, reference
from rover_replay.records import canonical, digest, parse
from . import (
    capture,
    comparison,
    dataset,
    fusion,
    observed,
    online,
    radius,
    select,
    uncertainty,
)


def audit_stream(model, x, rows, positions, gates, calibration=None, progress=None):
    """Reconstruct the filter a sample at a time, without batch features."""
    peaks = np.zeros(5)
    reasons = Counter()
    for i, row in enumerate(rows):
        raw = {k: v[i] for k, v in x.items()}
        stream = online.Filter(model, row["initial"])
        if calibration:
            scale, factor, expected = calibration
            meter = radius.Stream(scale, factor)
        for j, packet in enumerate(capture.unpack(raw)):
            info = (
                observed.Additional(**{k: raw[k][j] for k in capture.EXTRA})
                if model.recipe.fine
                else online.empty()
            )
            estimate = stream.step(packet, info)
            reasons[estimate.reason] += 1
            err = [abs(estimate.pose - positions[i, j]).max(), 0.0, 0.0, 0.0, 0.0]
            if j % 2:
                for h, name in enumerate(("weights", "residual", "prediction"), 1):
                    err[h] = abs(
                        getattr(estimate, name) - getattr(gates, name)[i, j // 2]
                    ).max()
            if calibration:
                value = meter.update(estimate, packet, info)
                err[4] = abs(value - expected[i, j])
            peaks = np.maximum(peaks, err)
        if progress and (i + 1) % 512 == 0:
            progress(f"stream {i + 1} / {len(rows)}")
    if not np.isfinite(peaks).all() or peaks.max() > 1e-9:
        raise ValueError("stream and batch disagree " + str(peaks))
    return dict(
        steps=sum(reasons.values()),
        reasons=dict(reasons),
        maximum=dict(
            zip(
                ("pose", "weights", "residual", "prediction", "radius"),
                peaks.tolist(),
                strict=True,
            )
        ),
    )


def diagnostics(data, poses, gates, calibration, model, progress):
    scale, factors, _ = calibration
    x = data.sensor
    if not model.recipe.fine:
        x = x | {k: np.zeros_like(x[k]) for k in capture.EXTRA}
    features = radius.sequence(x, poses, gates)
    radii = {k: a * factors[k] for k, a in scale.predict(features).items()}
    check = audit_stream(
        model,
        x,
        data.metadata,
        poses,
        gates,
        (scale, factors["recurrent"], radii["recurrent"]),
        progress,
    )
    support = x["valid"][:, 1::2]
    refined = x["refined"][:, 1::2]
    used = gates.weights[..., 1:].sum(-1) > 0
    blind = ~support.any((1, 2))
    if (
        not np.array_equal(poses[blind], x["pose"][blind])
        or (used & ~support.any(-1)).any()
        or not np.array_equal(poses[..., 2], x["pose"][..., 2])
    ):
        raise ValueError("unobserved correction")
    coverage = {}
    for group, idx in data.groups.items():
        coverage[group] = dict(
            launches=sum(int(data.metadata[i]["initial"]) for i in idx.ravel()),
            slots=idx.size * (radius.STEPS // 2),
            images=int(x["delivered"][idx].sum()),
            supported=int(support[idx].any(-1).sum()),
            short=int(support[idx][..., 0].sum()),
            long=int(support[idx][..., 1].sum()),
            refined=int(refined[idx].any(-1).sum()),
            direct_updates=int((gates.weights[idx][..., 3:].sum(-1) > 0).sum()),
            updated=int(used[idx].sum()),
            reference_slots=idx.size * radius.STEPS,
            reference_supported=data.support[idx].sum((0, 1, 2)).tolist(),
        )
    return radii, coverage, check


def control_poses(x, controls):
    yield "prior", x["pose"]
    yield "keyframe", profile.load().reader.evaluate(x)[0]
    for i, key in enumerate(reference.NAMES):
        yield key, controls[:, :, i]


def code():
    return dataset.code(
        select,
        uncertainty,
        radius,
        online,
        comparison,
        comparison.earlier,
        reference,
        profile,
        fusion,
        observed,
    )


def run(source, models, scales, out, verify=False, progress=None):
    (name, readers, selection), calibration, prior = uncertainty.read(
        source, models, scales
    )
    data = source.open("test")
    if data.motions & prior or (len(data.metadata), len(data.motions)) != (
        (90, 18) if source.pilot else (6144, 1536)
    ):
        raise ValueError("unexpected or reused test drive")
    if progress:
        progress(f"verified {len(data.metadata)} presentations")
    x = data.sensor
    output = dict(control_poses(x, data.reference))
    for key, reader in readers.items():
        poses, gates = reader.evaluate(x)
        if key in output or not np.array_equal(poses[..., 2], x["pose"][..., 2]):
            raise ValueError("duplicate reader or changed heading")
        output[key] = poses
        if key == name:
            radii, availability, stream = diagnostics(
                data, poses, gates, calibration, reader, progress
            )
            details = vars(gates)
        if progress:
            progress(f"evaluated {key}")
    errors = np.stack(
        [radius.norm(a[..., :2] - data.truth[..., :2]) for a in output.values()],
        axis=-1,
    )
    results = comparison.summarize(errors, list(output), name, data.groups, radii)
    buffer = io.BytesIO()
    np.savez_compressed(
        buffer,
        truth=data.truth,
        delivered=x["delivered"],
        support=data.support,
        valid=x["valid"],
        refined=x["refined"],
        **details,
        **{"pose_" + k: v for k, v in output.items()},
        **{"radius_" + k: v for k, v in radii.items()},
    )
    arrays = cohort.save(out / "predictions.npz", buffer.getvalue(), verify)
    index = cohort.store(out / "index.json", list(data.metadata), verify)
    report = dict(
        format="precision-evaluation-1",
        scope="synthetic",
        pilot=source.pilot,
        selection=selection,
        selected=name,
        calibration=calibration[2],
        driver=digest(Path(__file__).read_bytes()),
        code=code(),
        earlier=profile.PROFILE,
        targeted=reference.profile.PROFILE,
        methods=list(output),
        inputs=data.identities,
        arrays=arrays,
        index=index,
        seed=comparison.earlier.SEED,
        draws=comparison.earlier.DRAWS,
        streaming=stream,
        availability=availability,
        results=results,
        decision=comparison.decision(results, name),
    )
    return cohort.store(out / "report.json", report, verify)


def read(out, pilot, name, selection):
    raw = (out / "report.json").read_bytes()
    doc = parse(raw)
    idx = (out / "index.json").read_bytes()
    data = (out / "predictions.npz").read_bytes()
    if (
        raw != canonical(doc) + b"\n"
        or doc["format"] != "precision-evaluation-1"
        or doc["scope"] != "synthetic"
        or doc["pilot"] is not pilot
        or doc["selection"] != selection
        or doc["selected"] != name
        or doc["driver"] != digest(Path(__file__).read_bytes())
        or doc["code"] != code()
        or doc["earlier"] != profile.PROFILE
        or doc["targeted"] != reference.profile.PROFILE
        or digest(idx) != doc["index"]
        or digest(data) != doc["arrays"]
        or comparison.decision(doc["results"], name) != doc["decision"]
    ):
        raise ValueError("different comparison record")
    return digest(raw), doc, parse(idx), np.load(io.BytesIO(data), allow_pickle=False)


def main():
    p = argparse.ArgumentParser(description=__doc__)
    capture.arguments(p)
    for key in ("models", "scales", "out"):
        p.add_argument(key, type=Path)
    a = p.parse_args()
    print(
        run(
            dataset.Source(capture.paths(a), a.pilot),
            a.models,
            a.scales,
            a.out,
            a.verify,
            lambda s: print(s, flush=True),
        )
    )


if __name__ == "__main__":
    main()
