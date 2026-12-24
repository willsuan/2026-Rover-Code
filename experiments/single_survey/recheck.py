"""Return the contour and measured mask, rechecking close scores using NumPy."""

from __future__ import annotations
import argparse
from dataclasses import dataclass
from pathlib import Path
import time

import cv2
import numpy as np

from hazard_map import blocks, corpus, world
from hazard_map.evaluate import PARTS
from rover_replay.records import canonical, digest, parse, seal, natural

from . import parity, project, runtime, timing

BAND = 0.0001
FRESH = 773647
ORDER = 773649


@dataclass(frozen=True)
class Decision:
    raised: np.ndarray
    measured: np.ndarray
    reason: str
    rechecked: bool


def borderline(risk, threshold):
    if not np.isfinite(risk).all() or risk.min() < 0 or risk.max() > 1:
        raise ValueError("invalid contour ranking")
    return bool(np.min(abs(risk.astype(float) - threshold / 100)) <= BAND)


def predict(m, arm, image, *, reference=False, always_graph=False):
    """One selected mode per call. A recheck reruns the original image, too."""
    if arm not in project.KINDS or (reference and always_graph):
        raise ValueError("survey mode")
    slow = m.models[arm]
    if reference:
        p = project.patch(image)
        a = slow.predict(p)
        fallback = False
    else:
        p = m.native.patch(image, arm != "measured")
        a = m.compiled[arm].predict(p)
        fallback = not always_graph and borderline(a.risk, slow.threshold)
        if fallback:
            p = project.patch(image)
            a = slow.predict(p)
    return Decision(a.raised, p.preview.field[1] >= 0.30, p.preview.reason, fallback)


def fingerprint(d):
    return digest(
        canonical([d.reason, d.rechecked]) + np.stack((d.raised, d.measured)).tobytes()
    )


def check_group(m, source, part, seed, progress=None):
    spec, entries, key = corpus.catalog(source, part)
    if spec["seed"] != seed or spec["groups"] != world.PARTS[part][0]:
        raise ValueError("numerical test partition")
    changes = {}
    repeated = {arm: [] for arm in m.models}
    trace = []
    for entry in entries:
        data = blocks.load(source / part / entry["name"], entry, corpus.check)
        for i, stack in enumerate(data["frames"], entry["first"]):
            image = stack[0]
            for arm in m.models:
                ref = predict(m, arm, image, reference=True)
                raw = predict(m, arm, image, always_graph=True)
                checked = predict(m, arm, image)
                for label, result in (("raw", raw), ("checked", checked)):
                    parity.diagnostic(
                        changes, arm + "_" + label, i, result.raised, ref.raised
                    )
                    if result.reason != ref.reason or not np.array_equal(
                        ref.measured, result.measured
                    ):
                        raise ValueError("changed measured support")
                if checked.rechecked:
                    repeated[arm].append(i)
                trace.append([fingerprint(q) for q in (ref, raw, checked)])
        if progress and (i + 1) % 256 == 0:
            progress(str((part, i + 1)))
    passed = all(changes[arm + "_checked"]["changed_images"] == 0 for arm in m.models)
    return dict(
        source=key,
        n=spec["groups"],
        passed=passed,
        rechecked=repeated,
        changes=changes,
        outputs=digest(canonical(trace)),
    )


def order(n):
    rng = np.random.default_rng(ORDER)
    names = [
        (a, b) for a in sorted(project.KINDS) for b in ("reference", "graph", "recheck")
    ]
    for _ in range(n):
        yield [names[j] for j in rng.permutation(len(names))]


def sample(m, images):
    rows = []
    for image, arms in zip(images, order(len(images)), strict=True):
        for arm, mode in arms:
            begin = time.perf_counter_ns()
            result = predict(
                m,
                arm,
                image,
                reference=mode == "reference",
                always_graph=mode == "graph",
            )
            ns = time.perf_counter_ns() - begin
            rows.append(
                dict(
                    arm=arm,
                    mode=mode,
                    ns=ns,
                    rechecked=result.rechecked,
                    output=fingerprint(result),
                )
            )
    return rows


def stats(rows, n):
    summary = {}
    for row, (arm, mode) in zip(
        rows, (x for batch in order(n) for x in batch), strict=True
    ):
        natural(row["ns"], 1)
        if (
            arm != row["arm"]
            or mode != row["mode"]
            or type(row["rechecked"]) is not bool
            or (row["rechecked"] and mode != "recheck")
            or len(row["output"]) != 64
        ):
            raise ValueError("recheck timing evidence")
        summary.setdefault(arm + "_" + mode, []).append(row)

    def times(values):
        v = np.array([row["ns"] for row in values]) / 1e6
        return dict(
            median_ms=float(np.median(v)),
            p95_ms=float(np.quantile(v, 0.95)),
            max_ms=float(v.max()),
            slow=sum(row["rechecked"] for row in values),
        )

    return {k: times(v) for k, v in summary.items()}


def run(
    source,
    folder,
    compiled,
    out,
    *,
    warm=None,
    original=False,
    verify=False,
    progress=None,
):
    methods = runtime.Methods(folder, compiled)
    seed = 773091 if original else FRESH
    record = dict(
        format="survey-recheck-1",
        scope="synthetic",
        selection=methods.key,
        graphs=methods.graph_id,
        seed=seed,
        band=BAND,
        code={**parity.code(), "review": digest(Path(__file__).read_bytes())},
        numpy=np.__version__,
        opencv=cv2.__version__,
    )
    if warm is None:
        parts = {
            part: check_group(methods, source, part, seed, progress) for part in PARTS
        }
        record.update(parts=parts, passed=all(v["passed"] for v in parts.values()))
    else:
        if original:
            raise ValueError("time the new test only")
        pre, a = timing.examples(warm, "dev", 16, 386127)
        key, b = timing.examples(source, "test", 256, FRESH)
        if verify:
            rows = parse(out.read_bytes())["rows"]
        else:
            sample(methods, a)
            rows = sample(methods, b)
        record.update(
            warm=pre,
            source=key,
            n=len(b),
            order=ORDER,
            rows=rows,
            summary=stats(rows, len(b)),
            outputs=digest(canonical([[r["output"], r["rechecked"]] for r in rows])),
        )
    raw = canonical(record) + b"\n"
    if verify:
        if out.read_bytes() != raw:
            raise ValueError("changed borderline evidence")
    else:
        seal(out, raw)
    if record.get("passed") is False:
        raise ValueError("unresolved decision difference")
    return digest(raw)


def main():
    cv2.setNumThreads(1)
    p = argparse.ArgumentParser(description=__doc__)
    for k in ("source", "folder", "compiled", "out"):
        p.add_argument(k, type=Path)
    p.add_argument("--warm", type=Path)
    p.add_argument("--original", action="store_true")
    p.add_argument("--verify", action="store_true")
    print(run(**vars(p.parse_args()), progress=lambda x: print(x, flush=True)))


if __name__ == "__main__":
    main()
