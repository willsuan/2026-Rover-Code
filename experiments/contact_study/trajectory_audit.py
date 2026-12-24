"""Recount non-tire contacts on frozen closed-loop commands at every solver step."""

from __future__ import annotations
from collections import Counter
import argparse
import io
from pathlib import Path
from time import perf_counter

import numpy as np
from rover_dynamics.episodes import HISTORY
from rover_dynamics.run import Motor, Trace
from rover_replay import drive
from rover_replay.records import canonical, digest, parse, seal
from trajectory_study import aggregate, trials
from trajectory_study.simulate import Rollout, TILT_LIMIT, TICKS
from . import instrumented, replay


def audit(course, record, commands, poses, reference):
    aggregate.verify_record(record, poses, reference, commands)
    if commands.shape != (TICKS, 2) or commands.dtype != np.float32:
        raise ValueError("closed-loop command axes")
    rig = instrumented.Inspector(course.ground, Motor(**course.motor))
    start = rig.prefix(HISTORY)
    trace = Trace.stack(
        commands.astype(float), [start] + [rig.tick(*u) for u in commands]
    )
    impact = rig.contacts()
    if not np.array_equal(poses, trace.pose):
        raise ValueError("replayed trajectory differs from recorded pose")
    if not np.array_equal(impact.endpoint, trace.belly[1:]):
        raise ValueError("end-of-tick sensor mismatch")
    bounded = trace.belly[1:] | (trace.tilt[1:] > TILT_LIMIT)
    tick = int(bounded.argmax() + 1) if bounded.any() else None
    reason = "" if tick is None else "contact" if trace.belly[tick] else "tilt"
    if (tick, reason) != (record["hold_tick"], record["reason"]):
        raise ValueError("hold mismatch")
    logged = Rollout(trace, [], tick, reason, reference).metrics()
    if any(
        logged[k] != record["metrics"][k]
        for k in logged
        if k not in ("decisions", "missing_frames")
    ):
        raise ValueError("logged mechanical metrics changed")
    summary = impact.summary(rig.model)
    summary.update(
        success=logged["success"],
        no_contact_success=logged["success"] and summary["first_ms"] is None,
        qpos_sha256=digest(np.ascontiguousarray(trace.qpos).tobytes()),
    )
    return summary, impact


def compare(spec, rows, raw):
    reports = []
    peaks = []
    parts = []
    for i, row in enumerate(rows):
        case = trials.course(spec["seed"], spec["split"], row["index"])
        arms = {}
        force = []
        geometry = []
        for j, name in enumerate(trials.ARMS):
            try:
                value, impact = audit(
                    case,
                    row["arms"][name],
                    raw["commands"][i, j],
                    raw["poses"][i, j],
                    raw["reference"][i],
                )
            except (ValueError, RuntimeError) as error:
                raise RuntimeError(
                    f"replay {spec['split']}/{row['index']}/{name}"
                ) from error
            arms[name] = value
            force.append(impact.peak)
            geometry.append(impact.part)
        reports.append(dict(index=row["index"], arms=arms))
        peaks.append(np.stack(force))
        parts.append(np.stack(geometry))
    out = io.BytesIO()
    np.savez_compressed(out, peak=np.stack(peaks), part=np.stack(parts))
    return reports, out.getvalue()


def summarize(records):
    delays = [
        x["observed_ms"] - x["first_ms"]
        for x in records
        if x["observed_ms"] is not None
    ]
    if delays and min(delays) < 0:
        raise ValueError("early endpoint")
    parts = Counter(x["geometry"] for x in records if x["first_ms"] is not None)
    return dict(
        n=len(records),
        success=sum(x["success"] for x in records),
        no_contact_success=sum(x["no_contact_success"] for x in records),
        coarse=len(delays),
        fine=sum(parts.values()),
        additional=sum(parts.values()) - len(delays),
        earlier=sum(t > 0 for t in delays),
        delay_p95_ms=float(np.percentile(delays, 95)) if delays else None,
        delay_max_ms=max(delays, default=None),
        parts=dict(parts),
        fine_ticks=sum(x["fine_ticks"] for x in records),
        sampled_ticks=sum(x["sampled_ticks"] for x in records),
    )


def panel(root, out, split, *, verify=False, progress=None):
    import mujoco as mj

    spec, entries, identity = trials.inventory(root, split)
    if (
        spec["source"] != trials.sources()
        or spec["numpy"] != np.__version__
        or spec["physics"] != mj.mj_versionString()
    ):
        raise ValueError("unmatched solver or trial source")
    files = [Path(k.__file__) for k in (drive, aggregate, instrumented, replay)]
    files.append(Path(__file__))
    recipe = dict(
        format="solver-tracking-1",
        scope="simulation-only",
        source=identity,
        code={p.name: digest(p.read_bytes()) for p in files},
    )
    dest = out / split

    def publish(path, value):
        if verify:
            if path.read_bytes() != value:
                raise ValueError("different trajectory audit " + path.name)
        else:
            seal(path, value)

    key = canonical(recipe)
    publish(dest / "recipe.json", key)
    reports = []
    blocks = []
    begin = perf_counter()
    for entry in entries:
        name = entry["name"]
        path = dest / (name + ".json")
        numeric = dest / (name + ".npz")
        if verify or not path.exists():
            rows, raw = trials.read(root, split, entry)
            results, blob = compare(spec, rows, raw)
            doc = canonical(
                dict(
                    recipe=digest(key), input=entry, rows=results, archive=digest(blob)
                )
            )
            publish(numeric, blob)
            publish(path, doc)
        else:
            doc = path.read_bytes()
        record = parse(doc)
        if (
            doc != canonical(record)
            or record["input"] != entry
            or record["recipe"] != digest(key)
            or digest(numeric.read_bytes()) != record["archive"]
            or [a["index"] for a in record["rows"]]
            != list(range(entry["first"], entry["first"] + entry["count"]))
        ):
            raise ValueError("trajectory audit receipt")
        reports.extend(record["rows"])
        blocks.append(dict(name=name, digest=digest(doc)))
        if progress:
            progress(
                f"{split} {len(reports)}/{spec['count']} after {perf_counter() - begin:.1f}s"
            )
    indexed = {arm: [r["arms"][arm] for r in reports] for arm in trials.ARMS}
    result = canonical(
        dict(
            recipe=recipe,
            blocks=blocks,
            arms={k: summarize(v) for k, v in indexed.items()},
            total=summarize([r for rows in indexed.values() for r in rows]),
        )
    )
    publish(dest / "manifest.json", result)
    return digest(result)


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("source", type=Path)
    p.add_argument("output", type=Path)
    p.add_argument("parts", nargs="+", choices=trials.SPLITS)
    p.add_argument("--verify", action="store_true")
    a = p.parse_args()
    for part in a.parts:
        print(
            panel(
                a.source,
                a.output,
                part,
                verify=a.verify,
                progress=lambda s: print(s, flush=True),
            ),
            flush=True,
        )


if __name__ == "__main__":
    main()
