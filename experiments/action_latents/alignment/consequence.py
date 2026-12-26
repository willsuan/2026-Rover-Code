"""Does agreement of a single exposure remove dangerous depth substitutions?

All wheel-free decisions are independent of encoders. A disagreement can
only withhold a whole review. It cannot select a different drive.
"""

from __future__ import annotations
import argparse
from pathlib import Path
from time import perf_counter
import numpy as np
from rover_replay.records import canonical, digest

from .. import assessment as a, corpus
from ..association import detector
from ..envelope import draw, measure, study as sweep, trial
from . import archive, assess, panel, study

CONDITIONS = ("clean", "other_depth", "whole")


def substitute(data, condition):
    if condition not in CONDITIONS or set(data) != set(corpus.OBS) - {"encoder"}:
        raise ValueError("invalid wheel-free bundle")
    if not all(len(v) == corpus.SHARD for v in data.values()):
        raise ValueError("incomplete camera assignment")
    result = data.copy()
    if condition != "clean":
        result["disparity"] = np.roll(data["disparity"], 1, axis=0)
    if condition == "whole":
        result["video"] = np.roll(data["video"], 1, axis=0)
    return result


def block(obs, engine, models, levels, table):
    projection = panel.project(obs["video"][:, -1], obs["disparity"], models)
    idx = np.arange(corpus.SHARD)
    alt = np.roll(idx, 1)
    rows = {}
    for name in CONDITIONS:
        changed = substitute(obs, name)
        scores, ok = projection.evaluate(
            alt if name == "whole" else idx, idx if name == "clean" else alt, models
        )
        risk = scores[panel.SELECTED]
        alarm = detector.alarm(risk, ok, levels[panel.SELECTED])
        trials = [
            engine.inspect({k: x[i] for k, x in changed.items()}, wheels=False)
            for i in idx
        ]
        row = {k: np.stack([s[k] for s in trials]) for k in trials[0]}
        masks, _ = measure.masks(row, "blind", table["blind"], engine.fixed)
        target = masks["sweep_command"]
        rankings = a.Forecast(row["state"], row["risk"]).ranks()["endpoint"]
        rows[name] = dict(alarm=alarm, risks=risk, allowed=target, rank=rankings)
    if not np.array_equal(rows["clean"]["alarm"][alt], rows["whole"]["alarm"]):
        raise ValueError("whole-pair negative control")
    return rows


def report(row, actual, hit):
    blocked = row["alarm"]
    allowed = row["allowed"]
    if blocked.shape != (len(allowed),) or blocked.dtype != bool:
        raise ValueError("one veto per start")
    totals = {}
    decisions = {}
    for name, mask in (("before", allowed), ("after", allowed & ~blocked[:, None])):
        totals[name], decisions[name] = a.choices(row["rank"], mask, actual, hit)
    old, new = decisions["before"], decisions["after"]
    if np.any(new["selected"] != np.where(blocked[:, None], -1, old["selected"])):
        raise ValueError("a veto changed a retained decision")
    series = {
        key: new[key][:, 0].astype(float) - old[key][:, 0]
        for key in ("held", "useful", "terminal", "strike")
    }
    series["exposed"] = new["leak"].astype(float) - old["leak"]
    return dict(**totals, refused=int(blocked.sum()), paired=assess.paired(series)), {
        **row,
        "before": old["selected"],
        "after": new["selected"],
    }


def verdict(summaries):
    before = summaries["other_depth"]["before"]["primary"]["strikes"]
    after = summaries["other_depth"]["after"]["primary"]["strikes"]
    clean = summaries["clean"]
    lost = clean["before"]["primary"]["useful"] - clean["after"]["primary"]["useful"]
    return dict(
        removed=before - after,
        reduction=(before - after) / before if before else None,
        lost=lost,
        passes=before > 0
        and 2 * after <= before
        and 100 * lost <= 2 * clean["before"]["starts"],
    )


def evaluate(root, entries, engine, models, levels, table):
    collected = []
    for e in entries:
        obs = corpus.read(
            root, "test", e, keys=tuple(k for k in corpus.OBS if k != "encoder")
        )
        collected.append(block(obs, engine, models, levels, table))
    # Only motion endpoints and first contact are needed by choices().
    traces = [corpus.read(root, "test", e, keys=("path", "first_ms")) for e in entries]
    hit = np.concatenate([d["first_ms"] < 65535 for d in traces])
    path = np.concatenate([d["path"][:, :, 4::5] for d in traces])
    actual = np.pad(path, ((0, 0), (0, 0), (0, 0), (0, 2)))
    decisions = {"hit": hit, "path": path}
    summaries = {}
    for name in CONDITIONS:
        row = {
            k: np.concatenate([x[name][k] for x in collected])
            for k in collected[0][name]
        }
        summaries[name], records = report(row, actual, hit)
        decisions.update({name + "." + k: v for k, v in records.items()})
    return dict(conditions=summaries, decision=verdict(summaries)), decisions


def run(
    root,
    origin,
    paths,
    weights,
    signature,
    thresholds,
    lock,
    cut,
    prior,
    out,
    *,
    verify=False,
):
    study.release(signature, lock)
    models, fit = archive.load(weights, signature)
    levels = study.thresholds(thresholds, cut, lock)
    manifest = study.record(study.LOCKS / "suspension.json", study.PRIOR["suspension"])
    if origin == "original":
        cfg, entries, source = corpus.catalog(root, "test")
        if cfg != corpus.recipe("test", corpus.COUNTS["test"]):
            raise ValueError("wrong original case count")
    elif origin == "fresh":
        source = manifest["draws"]["test"]
        entries = draw.catalog(root, "test", source)
    else:
        raise ValueError("unknown reserve")
    if source == fit["source"]:
        raise ValueError("test contamination")
    table = sweep.read(
        prior, manifest["calibration"], sweep.selection(), source, pilot=False
    )
    engine = trial.Evaluator.load(paths)
    tic = perf_counter()
    summaries, decisions = evaluate(root, entries, engine, models, levels, table)
    elapsed = perf_counter() - tic
    meta = dict(
        version="agreement-consequences-1",
        origin=origin,
        source=source,
        model=signature,
        lock=lock,
        cut=cut,
        levels=manifest["calibration"],
        analysis=summaries,
        code=digest(Path(__file__).read_bytes()),
    )
    sha = study.save(out / origin, meta, decisions, verify)
    print("summary", origin, sha, flush=True)
    return {"elapsed": elapsed}


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("root", type=Path)
    p.add_argument("origin", choices=("original", "fresh"))
    p.add_argument("out", type=Path)
    for k in trial.Inputs.__annotations__:
        p.add_argument("--" + k, type=Path, required=True)
    for k in ("reader", "thresholds", "prior"):
        p.add_argument("--" + k, type=Path, required=True)
    for k in ("signature", "lock", "cut"):
        p.add_argument("--" + k, required=True)
    p.add_argument("--verify", action="store_true")
    p.add_argument("--timing", type=Path)
    a = p.parse_args()
    paths = trial.Inputs(**{k: getattr(a, k) for k in trial.Inputs.__annotations__})
    elapsed = run(
        a.root,
        a.origin,
        paths,
        a.reader,
        a.signature,
        a.thresholds,
        a.lock,
        a.cut,
        a.prior,
        a.out,
        verify=a.verify,
    )
    if a.timing:
        if a.verify:
            p.error("time first pass")
        corpus.write_once(a.timing, canonical(elapsed), False)


if __name__ == "__main__":
    main()
