"""Downstream effect of reducing video compute on the 1,024 development starts."""

from __future__ import annotations
import argparse
from dataclasses import replace
from pathlib import Path
import numpy as np
from rover_replay.records import canonical, digest, parse
from . import assessment, corpus, frozen, portable, screening
from . import video_audit, video_size

LOCKS = Path(__file__).with_name("locks")


def checked(root, side, source, identity, ref):
    video_size.grid(side)
    base = root / str(side)
    meta = (base / "identity.json").read_bytes()
    record = parse(meta)
    vectors = (base / "vectors.f16").read_bytes()
    if (
        canonical(record) != meta
        or record.get("version") != "dev-grid-1"
        or record.get("source") != source
        or record.get("reference") != identity
        or record.get("revision") != frozen.REVISION
        or record.get("side") != side
        or record.get("precision") != "fp16-weights"
        or record.get("features") != digest(vectors)
        or len(vectors) != 2 * 1024 * frozen.POOLS * frozen.WIDTH
    ):
        raise ValueError("unmatched development features")
    x = np.frombuffer(vectors, dtype="<f2").reshape(1024, frozen.POOLS, frozen.WIDTH)
    if video_audit.compare(ref, x) != record.get("similarity"):
        raise ValueError("altered feature comparison")
    return x, digest(meta)


def changes(allowed, reference, choices, original):
    if (
        allowed.ndim != 2
        or allowed.shape[1] != 7
        or allowed.shape != reference.shape
        or allowed.dtype != bool
        or reference.dtype != bool
        or choices.shape != (len(allowed), 5)
        or original.shape != choices.shape
        or any(
            x.dtype.kind != "i" or np.any((x < -1) | (x >= 7))
            for x in (choices, original)
        )
    ):
        raise ValueError("expected signed choices and seven support flags")
    for selected, mask in ((choices, allowed), (original, reference)):
        admitted = np.take_along_axis(mask, np.maximum(selected, 0), axis=1)
        if (
            not np.array_equal(
                selected >= 0, np.broadcast_to(mask.any(1)[:, None], selected.shape)
            )
            or not admitted[selected >= 0].all()
        ):
            raise ValueError("decision outside screen")
    delta = choices != original
    return dict(
        starts=len(allowed),
        decisions=choices.size,
        added=int((allowed & ~reference).sum()),
        removed=int((~allowed & reference).sum()),
        other_choice=int(delta.sum()),
        primary_changed=int(delta[:, 0].sum()),
        new_holds=int(((choices[:, 0] < 0) & (original[:, 0] >= 0)).sum()),
        resumed=int(((choices[:, 0] >= 0) & (original[:, 0] < 0)).sum()),
    )


def report(panel, calibration, name, old, new):
    geometry = panel.references()[1].probability

    def allow(pred):
        return screening.masks(pred, geometry, panel.support, calibration, name, 1)[
            "guarded"
        ]

    ref = allow(old)
    now = allow(new)
    methods = {}
    for key, costs in new.ranks().items():
        score, actions = assessment.choices(costs, now, panel.actual, panel.hit)
        base = assessment.decide(old.ranks()[key], ref)
        methods[key] = dict(
            primary=score["primary"],
            changes=changes(now, ref, actions["selected"], base),
        )
    acc = assessment.accuracy(new, panel.actual, panel.hit)
    return dict(
        endpoint_m=acc["endpoint_m"],
        brier=acc["risk"]["brier"],
        score_shift=assessment.stats(abs(new.probability - old.probability)),
        methods=methods,
    )


def run(data, models, archives, grids, calibration, video, identity, sides):
    import torch
    from . import evaluation, fit, forecast, study

    fit.configure("cpu")
    selection = evaluation.Selection.read(LOCKS, portable.PRIMARY, video)
    cutoff = evaluation.thresholds(calibration, selection, identity)["clean"]
    group = forecast.panel(data, "dev")
    source = group.data.hashes["source"]
    if len(group.data) != 1024 or source == cutoff["source"]["source"]:
        raise ValueError("expected separate complete development scene")

    def predict(x, key):
        sample = replace(
            group.data,
            inputs=dict(
                group.data.inputs, frozen=torch.from_numpy(x.astype(np.float32))
            ),
            hashes=dict(group.data.hashes, frozen=key),
        )
        return forecast.run_models(
            replace(group, data=sample),
            models,
            study.GROUPS["video"],
            pinned=selection.identities,
        )[0]

    ref, rid = frozen.read(data / "source", archives / "video-fp32", "dev")
    ref_models = predict(ref, rid)
    comparisons = {}

    def assess(x, key, old=False):
        forecasts = ref_models if old else predict(x, key)
        return dict(
            source=key,
            metrics={
                k: report(group, cutoff["thresholds"], k, ref_models[k], value)
                for k, value in forecasts.items()
            },
        )

    comparisons["fp32"] = assess(ref, rid, True)
    comparisons["bf16"] = assess(
        *frozen.read(data / "source", archives / "video-bf16", "dev")
    )
    for side in sides:
        comparisons[str(side)] = assess(*checked(grids, side, source, rid, ref))
    return dict(
        version="development-scales-1",
        source=source,
        selection=selection.digest,
        calibration=identity,
        comparisons=comparisons,
    )


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    for key in ("data", "models", "archives", "grids", "calibration", "out"):
        parser.add_argument(key, type=Path)
    parser.add_argument("--video", required=True)
    parser.add_argument("--identity", required=True)
    parser.add_argument(
        "--sides",
        type=int,
        nargs="+",
        choices=video_size.SIDES,
        default=video_size.SIDES,
    )
    parser.add_argument("--verify", action="store_true")
    a = parser.parse_args()
    if len(set(a.sides)) != len(a.sides):
        parser.error("repeated grid")
    doc = canonical(
        run(
            a.data,
            a.models,
            a.archives,
            a.grids,
            a.calibration,
            a.video,
            a.identity,
            a.sides,
        )
    )
    corpus.write_once(a.out, doc, a.verify)
    print(digest(doc), flush=True)


if __name__ == "__main__":
    main()
