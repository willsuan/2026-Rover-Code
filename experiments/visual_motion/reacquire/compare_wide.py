"""Check the physical pairing, compare tails and retain every changed decision."""

from __future__ import annotations

import argparse
from collections import Counter
from pathlib import Path
import numpy as np

from rover_replay.records import canonical, parse, digest, seal
from rover_dynamics.scores import distribution, paired
from . import cache, data, model, stress as T, wide


def study(prefix, part, reader, pilot):
    blob = Path(f"{prefix}-{part}.json").read_bytes()
    rec = parse(blob)
    if (
        rec["format"] != "wide-motion-1"
        or rec["part"] != part
        or rec["pilot"] is not pilot
        or rec["scope"] != "synthetic"
        or rec["selection"] != reader.key
        or rec["engine"] != digest(Path(wide.__file__).read_bytes())
        or rec["code"] != digest(Path(T.__file__).read_bytes())
        or rec["screen"] != digest(Path(T.screen.__file__).read_bytes())
        or rec["capture"] != digest(Path(data.__file__).read_bytes())
        or rec["dependencies"] != cache.identity()
    ):
        raise ValueError("different registration inputs")
    seed, key, groups = T.select(Path(f"{prefix}-pool") / str(part), part, pilot)
    if rec["source"] != key or rec["seed"] != seed:
        raise ValueError("different challenge source")
    sample = [(group, x) for group in T.screen.SETS for x in groups[group]]
    for (label, draw), row in zip(sample, rec["rows"], strict=True):
        if row["group"] != label or row["draw"] != draw:
            raise ValueError("unpaired low-progress condition")
        if set(row["appearances"]) != set(T.VIEWS):
            raise ValueError("appearance order or identity")
        shared = set()
        for case in row["appearances"].values():
            shared.add(
                canonical([case["motion"], case["truth"], case["estimates"]["prior"]])
            )
            check(case)
        if len(shared) != 1:
            raise ValueError("appearance changed the underlying motion")
    return rec["rows"], digest(blob)


def check(case):
    t = np.array(case["truth"])
    predictions = case["estimates"]
    if t.shape != (2,) or set(predictions) != set(T.METHODS):
        raise ValueError("incorrect displacement record")
    for k in T.METHODS:
        p = np.array(predictions[k])
        if p.shape != (2,) or np.linalg.norm(p - t) != case["error"][k]:
            raise ValueError("changed endpoint measurement")
    if case["reason"] and predictions["checked"] != predictions["selected"]:
        raise ValueError("correction after refusal")


def summarize(rows, views):
    a = [r["appearances"] for r in rows]
    errors = {
        k: np.array([[r[v]["error"][k] for v in views] for r in a]) for k in T.METHODS
    }
    accepted = np.array([[not r[v]["reason"] for v in views] for r in a])
    per = {k: x.mean(1) for k, x in errors.items()}
    stats = {
        k: dict(
            distribution(val),
            above80=int((errors[k] > 0.08).sum()),
            worst=float(errors[k].max()),
            any_above80=int((errors[k] > 0.08).any(1).sum()),
        )
        for k, val in per.items()
    }
    delta = paired(
        {k: per[k] for k in T.METHODS if k != "selected"},
        {k: per["selected"] for k in T.METHODS if k != "selected"},
    )
    v = errors["checked"]
    ref = errors["selected"]
    changes = []
    for i, j in zip(*np.where(accepted), strict=True):
        changes.append(
            dict(
                row=int(i),
                view=views[j],
                before_m=float(ref[i, j]),
                after_m=float(v[i, j]),
            )
        )
    return dict(
        motions=len(rows),
        presentations=int(v.size),
        scores=stats,
        paired=delta,
        reasons=dict(Counter(r[n]["reason"] or "accepted" for r in a for n in views)),
        improved=int((v < ref).sum()),
        worsened=int((v > ref).sum()),
        new_over80=int(((v > 0.08) & (ref <= 0.08)).sum()),
        removed_over80=int(((v <= 0.08) & (ref > 0.08)).sum()),
        changes=changes,
    )


def run(prefix, weights, out, *, pilot=False, verify=False):
    reader = model.Model.load(weights, pilot=pilot)
    joined = []
    sources = []
    for k in (0, 1):
        rows, key = study(prefix, k, reader, pilot)
        joined.extend(rows)
        sources.append(key)
    if len({r["draw"]["physics"] for r in joined}) != len(joined):
        raise ValueError("repeated stress trajectory")
    groups = {}
    for name in T.screen.SETS:
        draws = [r for r in joined if r["group"] == name]
        groups[name] = dict(
            all=summarize(draws, T.VIEWS),
            appearances={k: summarize(draws, [k]) for k in T.VIEWS},
        )
    test = groups["hard"]["all"]["paired"]["candidate_minus_reference"]["checked"]
    rec = dict(
        format="wide-score-1",
        scope="synthetic",
        pilot=pilot,
        groups=groups,
        primary=test,
        qualifies=bool(
            test["interval95"][1] < 0 and not groups["random"]["all"]["new_over80"]
        ),
        sources=sources,
        reader=reader.key,
        score=digest(Path(__file__).read_bytes()),
    )
    blob = canonical(rec) + b"\n"
    if verify:
        if out.read_bytes() != blob:
            raise ValueError("different wide score")
    else:
        seal(out, blob)
    return digest(blob)


def main():
    p = argparse.ArgumentParser(description=__doc__)
    for name in ("prefix", "weights", "out"):
        p.add_argument(name, type=Path)
    for name in ("verify", "pilot"):
        p.add_argument("--" + name, action="store_true")
    print(run(**vars(p.parse_args())))


if __name__ == "__main__":
    main()
