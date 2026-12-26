"""Replay measured geometry, tag corners and actual alternative pickup trials."""

from __future__ import annotations

import argparse
from dataclasses import asdict
from pathlib import Path

import cv2 as cv
import numpy as np
from active_grasp import demo
from grasp_revisit import recording as R
from rover_replay.records import canonical

from . import fixture as F, measure as M, trial as T

GROUPS = {
    "common": ("common_raw", "common_aligned", "nominal"),
    "moved_plate": ("nominal", "moved_unchecked", "moved_checked"),
    "tilt": ("tilt_raw", "tilt_checked", "tilt_plane"),
}


def rank(result):
    if result["unintended_contact"]:
        return 5
    if result["lost"]:
        return 4
    if result["other_failure"]:
        return 3
    if result["mechanical_refusal"]:
        return 2
    if not result["proposed"]:
        return 1
    return 0


def select(rows):
    candidates = {
        k: [] for k in ("recovery", "regression", "moved_plate", "tilt", "held")
    }
    for row in rows:
        x = row["outcomes"]
        before, after = (x[k] for k in GROUPS["common"][:2])
        if after["verified"] and not before["verified"]:
            candidates["recovery"].append((rank(before), row))
        if before["verified"] and not after["verified"]:
            candidates["regression"].append((rank(after), row))
        if x["moved_checked"]["registration_hold"] and x["moved_unchecked"]["proposed"]:
            candidates["moved_plate"].append((rank(x["moved_unchecked"]), row))
        if (
            x["tilt_plane"]["registration_hold"]
            and not x["tilt_checked"]["registration_hold"]
        ):
            candidates["tilt"].append(
                (rank(x["tilt_checked"]) if x["tilt_checked"]["proposed"] else -1, row)
            )
        if not before["proposed"] and not after["proposed"]:
            candidates["held"].append((0, row))
    used = set()
    for kind, records in candidates.items():
        for _, row in sorted(records, key=lambda t: -t[0]):
            if row["index"] not in used:
                used.add(row["index"])
                yield kind, kind if kind in GROUPS else "common", row
                break


def png(path, image, verify):
    ok, encoded = cv.imencode(".png", image)
    if not ok:
        raise ValueError("PNG output")
    return dict(file=path.name, sha256=R.save(path, encoded.tobytes(), verify))


def branch(item, decision, config, score):
    trace, impact = [], None
    grip = None
    if decision is not None and decision.proposed:
        d = decision.choice.pick
        grip = dict(
            chosen_m=d.chosen.point,
            yaw_rad=d.chosen.angle,
            anchor_m=d.anchor.point,
            view=d.chosen.index,
            pixel=d.chosen.pixel,
        )
        if score["mechanical"]:
            trace, impact = demo.replay(item, decision, score["transfer"])
    return dict(
        outcome=score, cameras=config.cameras, grip=grip, trace=trace, impact=impact
    )


def export(folder, i, key, kind, readers, pilot, verify, expected=None):
    item = T.fixture("target", i, pilot)
    row, observed = T.evaluate(i, item, readers)
    if expected is not None and canonical(row) != canonical(expected):
        raise ValueError("changed registered pickup")
    decisions, plans, images, rgb, z, calibration = observed
    views, evidence = M.inspect(calibration[key], images[key])
    if asdict(evidence) != row["audits"][key]["measurement"]:
        raise ValueError("changed tag fit")
    name = f"table-{key}-{i}"
    sensors = []
    for j, image in enumerate(images[key]):
        gray = png(folder / f"{name}-eye{j}-markers.png", image, verify)
        color = png(
            folder / f"{name}-eye{j}-rgb.png",
            cv.cvtColor(rgb[j, 0], cv.COLOR_RGB2BGR),
            verify,
        )
        depth = np.where(np.isfinite(z[j, 0]), np.rint(z[j, 0] * 40000), 0)
        if depth.min() < 0 or depth.max() > 65535:
            raise ValueError("depth range")
        axial = png(
            folder / f"{name}-eye{j}-depth.png", depth.astype(np.uint16), verify
        )
        sensors.append(
            dict(
                markers=gray,
                rgb=color,
                depth=axial,
                first_image_index=0,
                meters_per_depth_unit=1 / 40000,
                reported=calibration[key][j],
                tags=asdict(views[j]),
            )
        )
    paths = {
        k: branch(item, decisions.get(k), plans[k], row["outcomes"][k])
        for k in GROUPS[key]
    }
    # Evaluator metadata is appended after the recorded decisions and simulations.
    doc = dict(
        format="registered-grip-example-v1",
        scope="synthetic",
        approval=False,
        pilot=pilot,
        id=name,
        index=i,
        kind=kind,
        condition=key,
        scene=row["scene"],
        capture=row["capture"],
        input=row["input"],
        survey_mm=M.SURVEY,
        independent_ids=M.WITNESS,
        side_mm=M.SIDE_MM,
        views=sensors,
        registration=row["audits"][key],
        branches=paths,
        reference_error_mm=dict(
            before=F.localization_mm(item.seed, key, M.Change()),
            after=F.localization_mm(item.seed, key, evidence.candidate)
            if evidence.candidate is not None
            else None,
        ),
        **demo.frame(item),
    )
    path = folder / f"{name}.json"
    return dict(
        id=name,
        kind=kind,
        file=path.name,
        sha256=R.save(path, canonical(doc) + b"\n", verify),
    )


def main():
    p = argparse.ArgumentParser(description=__doc__)
    T.arguments(p)
    p.add_argument("--archive", type=Path)
    p.add_argument("--index", type=int)
    p.add_argument("--condition", choices=tuple(GROUPS), default="common")
    a = p.parse_args()
    if (a.index is None) == (a.archive is None):
        p.error("supply an archive or one index")
    readers = T.readers(a)
    if a.archive is None:
        entries = [
            export(
                a.root, a.index, a.condition, "requested", readers, a.pilot, a.verify
            )
        ]
    else:
        rows, _ = T.load(a.archive, "target", readers, a.pilot)
        entries = [
            export(a.root, row["index"], k, kind, readers, a.pilot, a.verify, row)
            for kind, k, row in select(rows)
        ]
    doc = dict(
        format="table-pickup-examples-v1",
        scope="synthetic",
        approval=False,
        pilot=a.pilot,
        registration=readers.registration.key,
        grip=readers.grip.key,
        episodes=entries,
    )
    print(
        [v["id"] for v in entries],
        R.save(a.root / "index.json", canonical(doc) + b"\n", a.verify),
    )


if __name__ == "__main__":
    main()
