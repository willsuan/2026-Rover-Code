"""Join frozen estimates to independent targets and preserve all error records."""

from __future__ import annotations

import argparse
from collections import Counter
from pathlib import Path
import io
import numpy as np

from . import (
    calibrate,
    cohort as C,
    comparison as B,
    design as D,
    edges as E,
    online,
    quality as Q,
    reference,
)


def replay(x, metadata, reader, positions, mass, residual, report):
    peak = np.zeros(3)
    reasons = Counter()
    intervals = 0
    for i, row in enumerate(metadata):
        stream = online.Filter(reader, row["initial"])
        for j in range(x["pose"].shape[1]):
            p = E.Edges(
                *(
                    x[k][i, j]
                    for k in ("anchor", "delta", "statistics", "valid", "strong")
                )
            )
            obs = E.Update(
                j + 1, x["pose"][i, j], x["body"][i, j], x["delivered"][i, j], p
            )
            current = stream.advance(obs)
            diff = np.max(np.abs(current.pose - positions[i, j]))
            values = [diff, 0.0, 0.0]
            if j % 2:
                values[1] = np.max(np.abs(current.mass - mass[i, j // 2]))
                values[2] = np.max(np.abs(current.shift - residual[i, j // 2]))
            peak = np.maximum(peak, values)
            reasons[current.reason] += 1
            intervals += 1
        if report and (i + 1) % 256 == 0:
            report("stream " + str(i + 1))
    if not np.isfinite(peak).all() or peak.max() > 1.0e-10:
        raise ValueError("streaming and batch differ")
    return dict(
        n=intervals,
        pose_max=float(peak[0]),
        weight_max=float(peak[1]),
        shift_max=float(peak[2]),
        reasons=dict(reasons),
    )


def predict(data, readers, selected, q, report=None):
    x = data.sensor
    outputs = {}
    for name, model in readers.items():
        z = D.prepare(x, model.recipe)
        y, mass, shift = model.evaluate(x, z)
        if not np.array_equal(y[:, :, 2], x["pose"][:, :, 2]):
            raise ValueError("camera modified heading")
        if np.any(mass[:, :, 1:][~z.valid]) or np.any(
            np.linalg.norm(shift, axis=-1) > D.LIMIT * (1.0 - mass[:, :, 0]) + 1.0e-12
        ):
            raise ValueError("uncontrolled visual correction")
        outputs[name] = y
        if name == selected:
            evidence = Q.features(x, z, y, mass)
            radii = q.radius(evidence)
            stream = replay(x, data.metadata, model, y, mass, shift, report)
            diagnostics = dict(
                mass=mass,
                shift=shift,
                valid=z.valid,
                anchor=z.anchor,
                features=evidence.data,
                flagged=evidence.flagged,
            )
        if report:
            report("predicted " + name)
    return outputs, diagnostics, radii, evidence, stream


def availability(idx, data, valid, mass):
    x = data.sensor
    return dict(
        slots=int(idx.size * 25),
        images=int(x["delivered"][idx].sum()),
        initial=sum(int(data.metadata[i]["initial"]) for i in idx.ravel()),
        short=int(valid[idx][..., 0].sum()),
        long=int(valid[idx][..., 1].sum()),
        either=int(valid[idx].any(-1).sum()),
        used=int((mass[idx][..., 1:].sum(-1) > 0).sum()),
        reference_slots=int(idx.size * 50),
        reference_supported=[int(data.support[idx][..., k].sum()) for k in range(2)],
    )


def judge(result, name):
    primary = result["hard"]["scores"][name]["end_difference_m"]
    ordinary = result["ordinary"]["scores"][name]["end_difference_m"]
    return dict(
        primary=primary,
        ordinary=ordinary,
        improved=primary["interval95"][1] < 0,
        ordinary_within_margin=ordinary["mean"] <= 0.002,
    )


def run(source, folder, out, verify=False, progress=None):
    diagnostic, q, (name, readers, key), previous = calibrate.read(source, folder)
    # Only after recomputing selection and calibration from their inputs.
    data = source.read(*C.C.TEST, "ordinary")
    if data.motions & previous:
        raise ValueError("test motion reused")
    if progress:
        progress("verified " + str(len(data.metadata)))
    outputs, details, radii, evidence, stream = predict(
        data, readers, name, q, progress
    )
    for i, k in enumerate(reference.NAMES):
        outputs[k] = data.reference[:, :, i]
    methods = list(outputs)
    y = np.stack(list(outputs.values()), axis=2)
    errors = np.linalg.norm(y[..., :2] - data.truth[:, :, None, :2], axis=-1)
    end = errors[:, -1]
    path = errors.mean(1)
    result = B.summarize_all(data.metadata, end, path, methods, name, radii, evidence)
    availability_summary = {
        k: availability(idx, data, details["valid"], details["mass"])
        for k, idx in B.paired(data.metadata).items()
    }
    buf = io.BytesIO()
    np.savez_compressed(
        buf,
        end=end,
        path=path,
        positions=y,
        truth=data.truth,
        **details,
        **{"radius_" + k: v for k, v in radii.items()},
    )
    arrays = C.save(out / "predictions.npz", buf.getvalue(), verify)
    table = C.store(out / "index.json", list(data.metadata), verify)
    doc = dict(
        format="keyframe-test-1",
        scope="synthetic",
        pilot=source.pilot,
        selection=key,
        calibration=diagnostic,
        driver=C.digest(Path(__file__).read_bytes()),
        code=C.software(online, Q, B, calibrate, reference),
        methods=methods,
        selected=name,
        inputs=data.ids,
        arrays=arrays,
        index=table,
        seed=B.SEED,
        draws=B.DRAWS,
        streaming=stream,
        availability=availability_summary,
        results=result,
        accuracy=judge(result, name),
    )
    return C.store(out / "report.json", doc, verify)


def main():
    p = argparse.ArgumentParser(description=__doc__)
    for k in ("search", "pool", "data", "folder", "out"):
        p.add_argument(k, type=Path)
    for flag in ("pilot", "verify"):
        p.add_argument("--" + flag, action="store_true")
    a = p.parse_args()

    def report(s):
        print(s, flush=True)

    print(
        run(
            C.Source(a.search, a.pool, a.data, a.pilot),
            a.folder,
            a.out,
            a.verify,
            report,
        )
    )


if __name__ == "__main__":
    main()
