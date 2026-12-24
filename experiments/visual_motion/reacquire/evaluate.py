"""Paired evaluation of the locked recovery choice on fresh motions."""

from __future__ import annotations

from collections import Counter
from pathlib import Path
import argparse
import io

import numpy as np

from rover_replay.records import canonical, digest, parse, seal
from . import cache, data, features as F, model


def compare(error, a, b, draws):
    candidate, reference = error[a], error[b]
    delta = candidate - reference
    means = delta[draws].mean(axis=1)
    return dict(
        candidate=a,
        reference=b,
        mean_m=float(delta.mean()),
        interval95_m=np.quantile(means, [0.025, 0.975]).tolist(),
        improved=int((delta < 0).sum()),
        worsened=int((delta > 0).sum()),
        new_over80=np.flatnonzero((candidate > 0.08) & (reference <= 0.08)).tolist(),
        removed_over80=np.flatnonzero(
            (candidate <= 0.08) & (reference > 0.08)
        ).tolist(),
    )


def summarize(v, shift):
    return dict(
        n=len(v),
        mean_m=float(v.mean()),
        median_m=float(np.median(v)),
        p95_m=float(np.quantile(v, 0.95)),
        worst_m=float(v.max()),
        index=int(v.argmax()),
        above80=int((v > 0.08).sum()),
        unchanged=int(np.all(shift == 0, axis=1).sum()),
    )


def report(learned, x, rows):
    delta = F.variants(x, learned)
    estimate = {k: x["prior"] + a for k, a in delta.items()}
    error = {k: np.linalg.norm(a - x["truth"], axis=1) for k, a in estimate.items()}
    draws = np.random.default_rng(257901).integers(
        len(rows), size=(4000, len(rows)), dtype=np.int32
    )
    pairs = [
        (learned.method, "prior"),
        ("ordinary", "left"),
        ("checked", "ordinary"),
        ("spectral", "ordinary"),
        ("guarded", "spectral"),
        ("constant", "spectral"),
        ("appearance", "constant"),
        ("context", "appearance"),
        ("context", "guarded"),
        ("projected", "spectral"),
        ("limited", "guarded"),
        ("projected_appearance", "appearance"),
        ("projected_context", "context"),
        (learned.method, "constant"),
        (learned.method, "guarded"),
    ]
    result = dict(
        projection=dict(Counter(z["status"] for z in rows)),
        supported=x["supported"].sum(0).tolist(),
        accepted=x["accepted"].sum(0).tolist(),
        errors={k: summarize(v, delta[k]) for k, v in error.items()},
        differences={
            a + "_vs_" + b: compare(error, a, b, draws) for a, b in dict.fromkeys(pairs)
        },
    )
    return result, delta


def verify_motion(ref, rows, x, part):
    if part in ("short", "long"):
        return
    if [r["motion"] for r in rows] != [r["motion"] for r in ref[: len(rows)]]:
        raise ValueError("different motion in paired observations")
    if part == "blank" and (np.any(x["supported"]) or x["early"].any()):
        raise ValueError("motion inferred without texture")


def run(directory, root, folder, out, *, pilot=False, verify=False, progress=None):
    learned = model.Model.load(folder, pilot=pilot)
    sel = parse((folder / "selection.json").read_bytes())
    known = set()
    for part in ("fit", "dev"):
        rows, _, key = cache.read(directory, root, part, pilot=pilot)
        if sel[part] != key:
            raise ValueError("changed model inputs")
        known.update(r["motion"] for r in rows)

    def save(path, blob):
        if verify:
            if path.read_bytes() != blob:
                raise ValueError("different held-out results")
        else:
            seal(path, blob)

    collection = {}
    baseline = None
    for part in tuple(data.SIZES)[2:]:
        rows, x, key = cache.read(directory, root, part, pilot=pilot)
        if {r["motion"] for r in rows} & known:
            raise ValueError("held-out data in model development")
        if part == "test":
            baseline = rows
        verify_motion(baseline, rows, x, part)
        result, corrections = report(learned, x, rows)
        if part == "blank" and any(d.any() for d in corrections.values()):
            raise ValueError("textureless correction")
        buf = io.BytesIO()
        np.savez_compressed(
            buf,
            prior=x["prior"],
            truth=x["truth"],
            **{"change_" + k: v for k, v in corrections.items()},
        )
        raw = buf.getvalue()
        save(out / (part + ".npz"), raw)
        collection[part] = dict(result, source=key, records=digest(raw))
        if progress:
            progress(str((part, result["errors"][learned.method])))
    doc = dict(
        format="gap-evaluation-1",
        pilot=pilot,
        scope="synthetic",
        code=digest(Path(__file__).read_bytes()),
        selection=learned.key,
        selected=learned.method,
        parts=collection,
    )
    raw = canonical(doc) + b"\n"
    save(out / "results.json", raw)
    return digest(raw)


def main():
    p = argparse.ArgumentParser(description=__doc__)
    for name in ("directory", "root", "folder", "out"):
        p.add_argument(name, type=Path)
    for name in ("verify", "pilot"):
        p.add_argument("--" + name, action="store_true")
    print(run(**vars(p.parse_args()), progress=lambda x: print(x, flush=True)))


if __name__ == "__main__":
    main()
