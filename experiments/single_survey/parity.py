"""Replay full recordings through the reference and compiled survey stacks."""

from __future__ import annotations
import argparse
import io
from pathlib import Path

import cv2
import numpy as np
from hazard_map import analytic, blocks, corpus, features, predict
from hazard_map.evaluate import PARTS
from rover_replay.records import digest, canonical, parse, seal

from . import project, runtime


def maxima(summary, key, left, right, limit=None):
    v = float(
        np.max(abs(np.asarray(left, dtype=float) - np.asarray(right, dtype=float)))
    )
    if not np.isfinite(v) or limit is not None and v > limit:
        raise ValueError("different " + key)
    summary[key] = max(summary.get(key, 0.0), v)


def patch_check(summary, p, q):
    a, b = p.preview, q.preview
    if (
        (a.reason, a.points, a.plane is None) != (b.reason, b.points, b.plane is None)
        or not np.array_equal(a.field[1] > 0, b.field[1] > 0)
        or not np.array_equal(features.measured(q.channels), b.field[1] > 0)
    ):
        raise ValueError("different support or observation")
    if a.plane is not None:
        maxima(summary, "plane", a.plane, b.plane, 1e-8)
    maxima(summary, "preview", a.field, b.field, 1e-6)
    maxima(summary, "features", p.channels, q.channels, 1e-5)
    count = int(np.count_nonzero(p.channels.astype("f2") != q.channels.astype("f2")))
    summary["rounded_differences"] = summary.get("rounded_differences", 0) + count
    return count


def diagnostic(report, key, index, mask, expected):
    q = report.setdefault(key, dict(changed_images=0, added=0, removed=0, indices=[]))
    if not np.array_equal(mask, expected):
        q["changed_images"] += 1
        q["added"] += int(np.sum(mask & ~expected))
        q["removed"] += int(np.sum(~mask & expected))
        q["indices"].append(index)


def mask_set(folder, part, entry):
    blob = (folder / (part + ".npz")).read_bytes()
    if digest(blob) != entry["archive"]:
        raise ValueError("different original masks")
    with np.load(io.BytesIO(blob), allow_pickle=False) as z:
        return {
            k: np.unpackbits(z[k], axis=-1, count=features.PLAN[1]).astype(bool)
            for k in ("single", "tuned", *project.KINDS)
        }


def test_frame(m, image, stored, i, errors, changes):
    p = project.patch(image)
    q = m.native.patch(image)
    bare = m.native.patch(image, False)
    count = patch_check(errors, p, q)
    if not np.array_equal(
        project.ablate(q.channels, "measured"), bare.channels
    ) or not np.array_equal(q.preview.field, bare.preview.field):
        raise ValueError("height rays changed original observation")
    truth = stored["single"][i]
    for part in (p, q):
        if not np.array_equal(analytic.original(part.preview.field[None])[0], truth):
            raise ValueError("original measurement mask changed")
    for name, frame in (("tuned", p), ("tuned_native", bare)):
        raised = analytic.apply(frame.channels[None].astype("f2"), m.rule)[0][0]
        diagnostic(changes, name, i, raised, stored["tuned"][i])
    ready = np.array([p.preview.plane is not None and not p.preview.reason])
    for arm, net in m.models.items():
        expected = stored[arm][i]
        native = bare if arm == "measured" else q
        a = predict.raw(net.kind, net.params, project.ablate(p.channels, arm)[None])
        b = a if not count else predict.raw(net.kind, net.params, native.channels[None])
        c = m.compiled[arm].raw(native)
        ref = predict.decode(a, ready, net.threshold)
        diagnostic(changes, arm, i, ref.raised[0], expected)
        for name, out in ((arm + "_native", b), (arm + "_opencv", c)):
            maps = predict.decode(out, ready, net.threshold)
            maxima(errors, name + "_logits", a, out)
            maxima(errors, name + "_risk", ref.risk, maps.risk)
            maxima(errors, name + "_height_m", ref.height, maps.height)
            diagnostic(changes, name, i, maps.raised[0], expected)


def code():
    root = Path(__file__).resolve().parents[2]
    return {
        p: digest((root / p).read_bytes())
        for p in (
            "experiments/single_survey/parity.py",
            "experiments/single_survey/runtime.py",
            "tools/survey_native/binding.cpp",
            "tools/survey_native/survey.hpp",
            "tools/stereo_preview/projection.hpp",
        )
    }


def check(
    source, folder, compiled, results, out, *, pilot=False, verify=False, progress=None
):
    m = runtime.Methods(folder, compiled, pilot)
    note = (results / "results.json").read_bytes()
    doc = parse(note)
    if (
        doc["selection"] != m.key
        or doc["pilot"] is not pilot
        or doc["format"] != "single-results-1"
        or canonical(doc) + b"\n" != note
    ):
        raise ValueError("wrong survey scores")
    parts = {}
    for part in PARTS:
        capture, entries, key = corpus.catalog(source, part)
        info = doc["parts"][part]
        if key != info["capture"] or capture["groups"] != info["n"]:
            raise ValueError("image order differs")
        masks = mask_set(results, part, info)
        errors, changes = {}, {}
        for e in entries:
            data = blocks.load(source / part / e["name"], e, corpus.check)
            for i, stack in enumerate(data["frames"], e["first"]):
                test_frame(m, stack[0], masks, i, errors, changes)
            if progress and (i + 1) % 256 == 0:
                progress(str((part, i + 1)))
        parts[part] = dict(n=info["n"], capture=key, maximum=errors, changes=changes)
        if progress:
            progress(str((part, {k: v["changed_images"] for k, v in changes.items()})))
    summary = dict(
        format="one-depth-parity-1",
        scope="synthetic",
        pilot=pilot,
        code=code(),
        source=digest(note),
        graphs=m.graph_id,
        numpy=np.__version__,
        opencv=cv2.__version__,
        parts=parts,
    )
    raw = canonical(summary) + b"\n"
    if verify:
        if out.read_bytes() != raw:
            raise ValueError("different survey parity")
    else:
        seal(out, raw)
    return digest(raw)


def main():
    cv2.setNumThreads(1)
    p = argparse.ArgumentParser(description=__doc__)
    for k in ("source", "folder", "compiled", "results", "out"):
        p.add_argument(k, type=Path)
    p.add_argument("--pilot", action="store_true")
    p.add_argument("--verify", action="store_true")
    print(check(**vars(p.parse_args()), progress=lambda x: print(x, flush=True)))


if __name__ == "__main__":
    main()
