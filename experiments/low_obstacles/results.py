"""Summarize extra refusals, lost deliveries, substitutions and contact events."""

from __future__ import annotations
from collections import Counter
from pathlib import Path
import numpy as np
from rover_replay.records import digest, canonical
from . import transfer as T

SAMPLES = 4000


def paired(x):
    """Binary paired effects, sampled by complete matched camera fixture."""
    values = x.astype(int) - x[:, :1].astype(int)
    if not len(values):
        raise ValueError("empty cohort")
    # Draw counts once for the entire comparison. Keep zero change scenes.
    rng = np.random.default_rng(9127)
    samples = []
    flat = values.reshape(len(x), -1)
    for _ in range(SAMPLES // 200):
        ids = rng.integers(len(x), size=(200, len(x)))
        counts = np.stack([np.bincount(row, minlength=len(x)) for row in ids])
        samples.append((counts @ flat) / len(x))
    q = np.quantile(np.concatenate(samples, 0), [0.025, 0.975], axis=0).reshape(
        2, *x.shape[1:]
    )
    return {
        name: {
            key: dict(
                more=int((values[:, i, j] > 0).sum()),
                fewer=int((values[:, i, j] < 0).sum()),
                rate_difference=float(values[:, i, j].mean()),
                interval95=q[:, i, j].tolist(),
            )
            for j, key in enumerate(T.VALUES)
            if key in ("verified", "contact", "attempt", "wrong")
        }
        for i, name in enumerate(T.METHODS)
        if i
    }


def describe(rows, *, full=False):
    v = np.stack([r[2] for r in rows])
    summary = {
        k: dict(zip(T.VALUES, a.tolist(), strict=True), declined=len(rows) - int(a[0]))
        for k, a in zip(T.METHODS, v.sum(0), strict=True)
    }
    out = dict(
        n=len(rows),
        methods=summary,
        reasons={
            k: dict(Counter(r[1]["status"][k] for r in rows)) for k in T.S.METHODS
        },
    )
    if full:
        out["vs_adaptive"] = paired(v)
        out["incidents"] = [
            dict(
                scene=s,
                review=review,
                contact=[k for k, a in zip(T.METHODS, x, strict=True) if a[2]],
                wrong=[k for k, a in zip(T.METHODS, x, strict=True) if a[3]],
            )
            for s, review, x in rows
            if x[:, 2:4].any()
        ]
    return out


def summary(rows):
    def group(field):
        return {
            k: describe([r for r in rows if r[0][field] == k])
            for k in sorted({r[0][field] for r in rows})
        }

    return dict(
        all=describe(rows, full=True), cases=group("case"), styles=group("style")
    )


def assess(root, parent, models, rule, pilot):
    groups = {"standard": [], "stress": [], "negative": []}
    keys = {}
    seen = set()
    for k in T.A.PARTS:
        rows, keys[k] = T.load(root, parent, k, models, rule, pilot=pilot)
        for scene, _, _ in rows:
            if scene["seed"] in seen or (not pilot and scene["seed"] == 49560006):
                raise ValueError("unmatched scenes")
            seen.add(scene["seed"])
        name = (
            "negative"
            if k in T.A.WRONG
            else "stress"
            if k == T.A.STRESS
            else "standard"
        )
        groups[name].extend(rows)
    return dict(
        format="low-transfer-results-1",
        scope="synthetic",
        pilot=pilot,
        experiments=keys,
        source=digest(Path(__file__).read_bytes()),
        models=models.profiles,
        threshold=rule.key,
        calibrated=rule.height is not None and rule.cnn is not None,
        draws=SAMPLES,
        groups={k: summary(v) for k, v in groups.items()},
    )


def main():
    p = T.arguments()
    p.add_argument("output", type=Path)
    a = p.parse_args()
    doc = assess(*T.inputs(a), a.pilot)
    print(T.R.save(a.output, canonical(doc) + b"\n", a.verify), doc["calibrated"])


if __name__ == "__main__":
    main()
