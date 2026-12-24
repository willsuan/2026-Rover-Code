"""Check every camera-to-contour decision against the saved study masks."""

from __future__ import annotations

import argparse
import io
from pathlib import Path

import cv2
import numpy as np

from hazard_map import blocks, features
from rover_replay.records import canonical, digest, parse, seal
from single_survey import parity as survey, recheck

from . import capture, runtime


def code():
    return dict(
        survey.code(),
        guard=digest(Path(recheck.__file__).read_bytes()),
        inference=digest(Path(runtime.__file__).read_bytes()),
        check=digest(Path(__file__).read_bytes()),
    )


def frames(source, part, pilot, limit=None):
    spec = capture.recipe(part, pilot)
    entries, key = blocks.inventory(source / part, spec)
    if limit is not None and not 0 < limit <= spec["groups"]:
        raise ValueError("stereo sequence length")

    def stream():
        for e in entries:
            data = blocks.load(source / part / e["name"], e, capture.check)
            for i, image in enumerate(data["pairs"], e["first"]):
                if limit is not None and i >= limit:
                    return
                yield image

    return key, stream()


def masks(results, part, meta):
    blob = (results / (part + ".npz")).read_bytes()
    if digest(blob) != meta["archive"]:
        raise ValueError("changed stereo mask list")
    with np.load(io.BytesIO(blob), allow_pickle=False) as z:
        return {
            k: np.unpackbits(z[k], axis=-1, count=features.PLAN[1]).astype(bool)
            for k in runtime.METHODS
        }


def check_pair(models, image, maps, i, stats):
    support = None
    reason = None
    outputs = []
    for arm in runtime.METHODS:
        ref = None
        for mode in runtime.MODES:
            v = models.run(arm, image, mode)
            if support is None:
                support = v.measured
                reason = v.reason
            if not np.array_equal(v.measured, support) or v.reason != reason:
                raise ValueError("changed stereo measured support")
            if reason and (v.raised.any() or v.measured.any()):
                raise ValueError("contour available without a plane")
            if mode == "reference":
                ref = v
                if not np.array_equal(v.raised, maps[arm][i]):
                    raise ValueError("different reference prediction")
            elif v.risk is not None:
                survey.maxima(stats["maximum"], arm + "_" + mode, ref.risk, v.risk)
            if v.rechecked:
                stats["fallback"][arm].append(i)
            survey.diagnostic(
                stats["changes"], arm + "_" + mode, i, v.raised, maps[arm][i]
            )
            outputs.append(v.raised)
    stats["withheld"] += int(bool(reason))
    return digest(np.stack([support, *outputs]).tobytes() + canonical(reason))


def run(
    source, folder, compiled, results, out, *, pilot=False, verify=False, progress=None
):
    models = runtime.Pipeline(folder, compiled, pilot)
    raw = (results / "results.json").read_bytes()
    doc = parse(raw)
    if (
        doc["selection"] != models.key
        or doc["format"] != "stereo-height-results-1"
        or doc["pilot"] is not pilot
        or doc["scope"] != "synthetic"
    ):
        raise ValueError("wrong stereo height results")
    parts = {}
    for part in capture.EVAL:
        meta = doc["parts"][part]
        maps = masks(results, part, meta)
        key, stream = frames(source, part, pilot)
        if key != meta["capture"]:
            raise ValueError("different stereo camera recording")
        stats = dict(
            withheld=0,
            maximum={},
            changes={},
            fallback={k: [] for k in runtime.METHODS},
        )
        outputs = []
        for i, pair in enumerate(stream):
            outputs.append(check_pair(models, pair, maps, i, stats))
            if progress and (i + 1) % 128 == 0:
                progress(str((part, i + 1)))
        if (
            len(outputs) != meta["n"]
            or stats["withheld"] != meta["support"]["no_plane"]
        ):
            raise ValueError("different number of usable stereo pairs")
        passed = all(
            not stats["changes"][arm + "_checked"]["changed_images"]
            for arm in runtime.METHODS
        )
        parts[part] = dict(
            **stats,
            n=len(outputs),
            source=key,
            outputs=digest(canonical(outputs)),
            passed=passed,
        )
        if progress:
            progress(
                str((part, passed, {k: len(v) for k, v in stats["fallback"].items()}))
            )
    passed = all(v["passed"] for v in parts.values())
    record = dict(
        format="stereo-parity-1",
        scope="synthetic",
        pilot=pilot,
        selection=models.key,
        graphs=models.graph_id,
        results=digest(raw),
        parts=parts,
        passed=passed,
        code=code(),
        numpy=np.__version__,
        opencv=cv2.__version__,
    )
    data = canonical(record) + b"\n"
    if verify:
        if out.read_bytes() != data:
            raise ValueError("changed stereo implementation evidence")
    else:
        seal(out, data)
    if not passed:
        raise ValueError("stereo prediction disagreement")
    return digest(data)


def main():
    cv2.setNumThreads(1)
    p = argparse.ArgumentParser(description=__doc__)
    for name in ("source", "folder", "compiled", "results", "out"):
        p.add_argument(name, type=Path)
    p.add_argument("--pilot", action="store_true")
    p.add_argument("--verify", action="store_true")
    print(run(**vars(p.parse_args()), progress=lambda x: print(x, flush=True)))


if __name__ == "__main__":
    main()
