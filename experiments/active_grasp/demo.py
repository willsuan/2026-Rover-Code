"""Export observed camera comparisons and audited geometry from simulation.

Only run in a dedicated process. The optional recorder samples the same
MuJoCo bodies at the original controller observations. A changed motion
digest is a hard failure. The reference geometry never enters inspection.
"""

from __future__ import annotations

import argparse
from dataclasses import asdict
import math
from pathlib import Path
from unittest.mock import patch

import cv2 as cv
import numpy as np

from grasp_revisit import recording as R, trial as T
from grip_depth.contact import DESTINATION
from rover_replay.manip import pick_trial
from rover_replay.manip.gripper import TABLE, Gripper
from rover_replay.records import canonical, digest, identifier

from . import (
    archive,
    bundles,
    calibrate,
    confirm,
    confirmation_trial,
    contrast,
    motion,
    policy as P,
    rays as K,
    sensors,
)

BOXES = ("left_pad", "right_pad", "bridge", "handle", "stem", "head")
BONES = ("upper", "forearm", "wrist")


def box(sim, name):
    g = sim.model.geom(name)
    return dict(
        center_m=sim.data.geom_xpos[g.id].tolist(),
        size_m=(2.0 * g.size).tolist(),
        rotation=sim.data.geom_xmat[g.id].reshape(3, 3).tolist(),
    )


def replay(item, decision, expected):
    samples = {}
    impacts = []

    class Instrumented(Gripper):
        def geometry(self):
            boxes = {k: box(self, k) for k in BOXES}
            joints = [self.data.body(k).xpos.tolist() for k in BONES]
            return dict(boxes=boxes, joints_m=joints + [boxes["bridge"]["center_m"]])

        def sense(self):
            observed = super().sense()
            samples[self.ms] = self.geometry()
            return observed

        def step(self, *args, **kwargs):
            try:
                return super().step(*args, **kwargs)
            except ValueError:
                if self.obstacle_hit:
                    # A contact can stop the solver between controller observations.
                    hit = next(
                        c
                        for c in self.data.contact
                        if c.geom1 in self.obstacles or c.geom2 in self.obstacles
                    )
                    impacts.append(
                        dict(
                            **self.obstacle_hit,
                            position_m=hit.pos.tolist(),
                            **self.geometry(),
                        )
                    )
                raise

    with patch.object(pick_trial, "Gripper", Instrumented):
        trial = T.simulate(item, decision.choice.pick, decision.landing)
    if digest(canonical(trial)) != expected:
        raise ValueError("instrumentation changed the simulated transfer")
    out = []
    for point in trial.get("trace", ()):
        ms, phase, *values = point
        poses = samples[ms]
        if not np.array_equal(values[3:6], poses["boxes"]["handle"]["center_m"]):
            raise ValueError("inconsistent load observation")
        out.append(
            dict(
                ms=ms,
                phase=phase,
                tip_m=values[:3],
                load_m=values[3:6],
                jaw_m=values[6:8],
                bottom_m=values[8],
                drift_m=values[9],
                load_n=values[10],
                **poses,
            )
        )
    impact = impacts[0] if impacts else None
    if (dict(ms=impact["ms"], part=impact["part"]) if impact else None) != trial.get(
        "obstacle_hit"
    ):
        raise ValueError("unmatched obstacle contact")
    return out, impact


def frame(item):
    truth = T.scene.make(item.seed, "pick", item.style)[1]
    source, yaw = T.guard_trial.locate(
        T.scene.calibration(item.seed, item.style), truth.center, truth.axis
    )
    obstacles = []
    for b in T.barriers.physical(source, yaw, item.obstacles()):
        c, s = math.cos(b.yaw), math.sin(b.yaw)
        obstacles.append(
            dict(
                center_m=[b.x, b.y, TABLE + 0.5 * b.height],
                size_m=[b.length, b.width, b.height],
                rotation=[[c, -s, 0], [s, c, 0], [0, 0, 1]],
            )
        )
    return dict(
        source_m=source,
        source_yaw_rad=yaw,
        handle_width_m=truth.width_m,
        obstacles=obstacles,
        table_z_m=TABLE,
        table_origin_m=[0.500, 0.083, TABLE],
        destination_m=DESTINATION,
    )


def heat(height):
    colors = np.array(
        [
            [17, 28, 56],
            [35, 69, 96],
            [23, 180, 193],
            [125, 233, 196],
            [255, 206, 91],
            [255, 94, 65],
        ],
        dtype=np.float32,
    )
    steps = [-0.010, 0.0, 0.012, 0.021, 0.034, 0.055]
    scaled = np.where(np.isfinite(height), height, 0)
    rgb = np.stack([np.interp(scaled, steps, channel) for channel in colors.T], -1)
    rgb[~np.isfinite(height)] = [6, 10, 20]
    return np.rint(rgb).astype(np.uint8)


DRIFT_DEG = 0.25


def bands(v, rgb, z, shifted, model, add):
    """Actual disjoint-window estimates and a separate calibrated depth fault."""

    def estimate(source, window):
        q = K.observe(source[window], v.image.focal, v.rig)
        return q.height(K.features(q, rgb[window]).estimate("learned", model))

    early = estimate(z, motion.EARLY)
    late = estimate(z, motion.LATE)
    fault = estimate(shifted, motion.LATE)
    add("early", heat(early))
    add("late", heat(late))
    add("yaw_fault", heat(fault))

    def difference(second):
        valid = np.isfinite(early) & np.isfinite(second)
        a, b = (np.clip((x - 0.010) / 0.014, 0, 1) for x in (early, second))
        m = np.where(valid, np.abs(a - b), 0)
        rgb = np.array([19, 42, 65]) + m[..., None] * [236, 155, 32]
        rgb[~valid] = [6, 10, 20]
        return np.rint(rgb).astype(np.uint8)

    add("observed_change", difference(late))
    add("fault_change", difference(fault))
    return dict(
        observed=asdict(motion.disagreement(early, late)),
        fault=asdict(motion.disagreement(early, fault)),
    )


def challenge(cameras, limit):
    scores = {
        k: max(v["motion"][k]["score"] for v in cameras) for k in ("observed", "fault")
    }
    return dict(
        fault_yaw_deg=DRIFT_DEG,
        views=2,
        affected="last_four_depth_exposures_only",
        limit=limit,
        scores=scores,
        stopped={k: w > limit for k, w in scores.items()},
    )


def views(folder, prefix, capture, n, rgb, z, model, verify, *, shifted=None):
    cameras = []
    pair = capture.final if n == 9 else capture.initial
    for i, v in enumerate(pair):
        files, hashes = {}, {}

        def add(name, image):
            path = folder / f"{prefix}-cam{i}-{name}.png"
            data = image[..., ::-1] if image.ndim == 3 else image
            ok, encoded = cv.imencode(".png", data)
            if not ok:
                raise ValueError("PNG encoding failure")
            hashes[name] = R.save(path, encoded.tobytes(), verify)
            files[name] = path.name

        check = bands(v, rgb[i], z[i], shifted[i], model, add) if n == 9 else None
        a = K.observe(z[i, :n], v.image.focal, v.rig)
        prediction = K.features(a, rgb[i, :n]).estimate("learned", model)
        estimated = a.depth(prediction)
        fused = np.where(np.isfinite(v.image.depth), estimated, np.nan)
        add("rgb", v.image.rgb)
        for name, values in (
            ("depth", z[i, n - 1]),
            ("baseline", v.image.depth),
            ("fused", fused),
        ):
            height = a.origin * (1.0 - values / a.floor)
            add(name, heat(height))
            metric = np.where(np.isfinite(values), np.rint(values * 40000.0), 0)
            if metric.min() < 0 or metric.max() > 65535:
                raise ValueError("depth outside 16-bit recording")
            add(name + "_axial", metric.astype(np.uint16))
        anchors = []
        for obs in (capture.initial[i], v):
            try:
                measured = P.A._reading(obs)
            except ValueError:
                anchors.append(None)
            else:
                anchors.append(
                    dict(
                        pixel=measured.pixel,
                        point_m=measured.point,
                        yaw_rad=measured.angle,
                    )
                )
        cameras.append(
            dict(
                **files,
                sha256=hashes,
                motion=check,
                focal_px=v.image.focal,
                rotation=v.rig.rotation.tolist(),
                translation_m=v.rig.translation.tolist(),
                anchors=anchors,
                missing_fraction=float(np.isnan(z[i, :n]).mean()),
            )
        )
    return cameras


def color_strip(pair, rgb, z, d, thresholds, measured):
    """World points only for directly supported samples in the proposed pad strips."""
    if measured is None:
        return None
    evidence = contrast.observe(pair, rgb, z)
    point = d.choice.pick.chosen
    area = evidence.strip(point)
    if measured != evidence.corridor(point):
        raise ValueError("contrast map disagrees with the veto")
    mask = area & evidence.observed
    x, y = evidence.frame.table(contrast.X[mask], contrast.Y[mask])
    return dict(
        limits=thresholds,
        maxima=measured,
        z_m=TABLE + contrast.HEIGHT,
        pitch_m=contrast.PITCH,
        columns=["x_m", "y_m", "appearance", "corroborated"],
        samples=np.column_stack((x, y, evidence.scores[mask])).tolist(),
    )


def measured_end(plan):
    """Axial observations in the same world frame as the handle center."""
    from . import precise

    d = plan.choices["all_sites"]
    p = d.choice.pick
    a = precise.axis(p.chosen.angle)

    def point(x):
        return precise.shift_point(p.anchor.point, a, x)

    estimate = plan.estimates["learned"]
    eyes = plan.eyes["learned"]
    return dict(
        anchor_m=p.anchor.point,
        nominal_top_z_m=TABLE + 0.032,
        tail_m=[point(x) for x in eyes] if eyes else [],
        center_m=point(estimate.center_m) if estimate else None,
        center_bounds_m=[point(estimate.lo), point(estimate.hi)] if estimate else [],
        lever_lo_m=precise.B.shift(p) - estimate.hi if estimate else None,
        minimum_m=precise.MIN_LEVER,
    )


def export(
    folder,
    name,
    kind,
    item,
    readers,
    model,
    limits,
    expected=None,
    verify=False,
    *,
    thresholds=None,
    offsets=None,
):
    identifier(name)
    if item.label != "pick":
        raise ValueError("only positive trials have mechanical imagery")
    spec, rgb, depth = calibrate.unpack(item)
    record = R.prepare(spec, rgb, depth)
    strip = None
    if offsets is not None and thresholds is None:
        raise ValueError("missing color calibration")
    if thresholds is None:
        result = P.inspect(spec, rgb, depth, readers, model, limits, only="guarded")
        available = result.decisions
        methods = dict(baseline="baseline", fused="guarded")
    else:
        b = bundles.Bundle(readers, model, limits)
        outcome = confirm.inspect(spec, rgb, depth, b, thresholds)
        result = outcome.prior
        if offsets is None:
            available = outcome.decisions
            source = "guarded"
            methods = dict(
                baseline="guarded" if kind == "prevented" else "baseline",
                fused="corroborated",
            )
        else:
            from . import precise

            plan = precise.inspect(spec, rgb, depth, b, thresholds, offsets)
            available = plan.choices
            if available["all_sites"] != outcome.decisions["all_sites"]:
                raise ValueError("different source proposal")
            source = "stationary"
            methods = (
                dict(baseline="all_sites", fused="lever")
                if kind == "balance_hold"
                else dict(baseline="lever", fused="placed")
            )
        strip = color_strip(
            record.final,
            rgb,
            depth,
            outcome.decisions[source],
            thresholds,
            outcome.scores[source],
        )
    selected = {k: available[v] for k, v in methods.items()}
    outcomes = T.score(item, selected, profile=archive.previous.PROFILE)
    if expected is not None:
        for label, source in methods.items():
            if any(expected[source][k] != v for k, v in outcomes[label].items()):
                raise ValueError("different comparison after replay")
    n = selected["baseline"].frames
    shifted = sensors.perturb(item, depth, DRIFT_DEG) if n == 9 else None
    cameras = views(folder, name, record, n, rgb, depth, model, verify, shifted=shifted)
    test = challenge(cameras, limits["learned"]) if n == 9 else None
    if (
        n == 9
        and test["scores"]["observed"] != motion.scores(result.agreement)["learned"]
    ):
        raise ValueError("visual evidence and gate disagree")
    records = {}
    decisions = {}
    for k, d in selected.items():
        row = outcomes[k]
        transfer = row.get("transfer")
        if transfer is not None and transfer not in records:
            records[transfer] = replay(item, d, transfer)
        q = d.choice.pick.chosen if d.proposed else None
        path, impact = records.get(transfer, ([], None))
        decisions[k] = dict(
            proposed=d.proposed,
            reason=row.get("reason") or row["outcome"],
            verified=row["verified"],
            contact=row["unintended_contact"],
            lost=row.get("reason") == "lost_grip",
            view=q.index if q else None,
            pixel=q.pixel if q else None,
            point_m=q.point if q else None,
            yaw_rad=q.angle if q else None,
            landing=asdict(d.landing) if d.proposed else None,
            error_m=row.get("error_m"),
            evidence=row.get("evidence"),
            transfer=transfer,
            trace=path,
            impact=impact,
        )
    doc = dict(
        format="paired-grip-demo-v1",
        scope="synthetic",
        approval=False,
        id=name,
        kind=kind,
        scene=asdict(item),
        frames_per_camera=n,
        views=cameras,
        decisions=decisions,
        input=digest(canonical(spec)),
        treatment=methods["fused"],
        methods=methods,
        strip=strip,
        counts=result.counts,
        adaptive_reason=result.adaptive_reason,
        kernel=model.key,
        stage=result.stage,
        motion_challenge=test,
        limits=limits,
        scores=motion.scores(result.agreement),
        axial_unit_m=0.000025,
        axial_missing=0,
        **frame(item),
    )
    if offsets is not None:
        doc["handle"] = measured_end(plan)
    path = folder / (name + ".json")
    key = R.save(path, canonical(doc) + b"\n", verify)
    return dict(id=name, file=path.name, kind=kind, sha256=key)


def index(folder, episodes, verify=False):
    doc = dict(format="paired-grip-examples-v1", scope="synthetic", episodes=episodes)
    return R.save(Path(folder) / "index.json", canonical(doc) + b"\n", verify)


def development():
    from near_surface.site_archive import fixture

    for part, i, kind in (
        ("small0", 3, "recovery"),
        ("stress", 3, "hold"),
        ("small1", 213, "hold"),
    ):
        yield f"pilot-{part}-{i}", kind, fixture(part, i, False), None


def selected(root, b):
    """First eligible paired examples in acquisition order, including a loss."""
    found = {}
    for part in archive.SIZES:
        if part in ("mixed", "negative"):
            continue
        rows, _ = archive.load(root, part, b)
        for row in rows:
            old = row["outcomes"]["baseline"]
            d = row["outcomes"]["guarded"]
            if d["frames"] != 9:
                continue
            if row["adaptive"] == "unstable" and not old["proposed"] and d["verified"]:
                tag = "recovery"
            elif (
                not old["proposed"]
                and not d["proposed"]
                and part in ("stress", "solid")
            ):
                tag = "hold"
            elif d["lost"]:
                tag = "loss"
            else:
                continue
            if tag not in found:
                i = row["index"]
                found[tag] = (
                    f"{part}-{i}",
                    tag,
                    archive.fixture(part, i),
                    row["outcomes"],
                )
    for tag in ("recovery", "hold", "loss"):
        if tag in found:
            yield found[tag]


def confirmed(root, key, limits):
    """Fresh transferred, withheld and failed outcomes after applying the paired veto."""
    found = {}
    for part in ("small", "stress", "solid", "mixed"):
        rows, _ = confirmation_trial.load(root, part, key, limits)
        for row in rows:
            d = row["outcomes"]
            old, guarded, new = [d[k] for k in ("baseline", "guarded", "corroborated")]
            if new["frames"] != 9:
                continue
            if not old["proposed"] and new["verified"]:
                tag = "recovery"
            elif guarded["unintended_contact"] and not new["proposed"]:
                tag = "prevented"
            elif (
                not old["proposed"]
                and not guarded["proposed"]
                and part in ("stress", "solid")
            ):
                tag = "hold"
            elif new["unintended_contact"]:
                tag = "contact"
            elif new["lost"]:
                tag = "loss"
            else:
                continue
            if tag not in found:
                i = row["index"]
                found[tag] = (
                    f"checked-{part}-{i}",
                    tag,
                    confirmation_trial.fixture(part, i),
                    d,
                )
    for tag in ("recovery", "hold", "prevented", "contact", "loss"):
        if tag in found:
            yield found[tag]


def placements(root, readers):
    """First 10 mm gain and regression, and first correctly withheld lost grip."""
    from . import precision_trial as trial

    found = {}
    for part in ("small", "stress", "solid", "mixed"):
        rows, _ = trial.load(root, part, readers)
        for row in rows:
            d = row["outcomes"]
            before, after = d["lever"], d["placed"]
            if d["all_sites"]["lost"] and not before["proposed"]:
                tag = "balance_hold"
            elif before["verified"] and not before["within_10"] and after["within_10"]:
                tag = "precision_gain"
            elif before["within_10"] and not after["within_10"]:
                tag = "precision_regression"
            else:
                continue
            if tag not in found:
                i = row["index"]
                found[tag] = (f"placement-{part}-{i}", tag, trial.fixture(part, i), d)
    for k in ("precision_gain", "balance_hold", "precision_regression"):
        if k in found:
            yield found[k]


def maps_only(folder, b, verify=False):
    """Supply static pilot views without launching a contact trial."""
    examples = []
    for name, _, item, _ in development():
        spec, rgb, z = calibrate.unpack(item)
        record = R.prepare(spec, rgb, z)
        shifted = sensors.perturb(item, z, DRIFT_DEG)
        cameras = views(
            folder, name, record, 9, rgb, z, b.model, verify, shifted=shifted
        )
        examples.append(
            dict(
                id=name,
                views=cameras,
                input=digest(canonical(spec)),
                motion_challenge=challenge(cameras, b.limits["learned"]),
            )
        )
    doc = dict(
        format="stationary-map-examples-v1", scope="synthetic", episodes=examples
    )
    return R.save(folder / "maps.json", canonical(doc) + b"\n", verify)


def main():
    cv.setNumThreads(1)
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("output", type=Path)
    src = p.add_mutually_exclusive_group(required=True)
    src.add_argument("--archive", type=Path)
    src.add_argument("--development", action="store_true")
    src.add_argument("--maps-only", action="store_true")
    p.add_argument("--verify", action="store_true")
    p.add_argument(
        "--confirmation",
        type=Path,
        help="Second-study thresholds. Use that study's archive.",
    )
    p.add_argument(
        "--placement",
        type=Path,
        help="Third-study offsets. Requires --confirmation and a placement archive.",
    )
    a = p.parse_args()
    b = bundles.load()
    if a.placement and not a.confirmation:
        p.error("--placement requires --confirmation")
    if a.confirmation and not a.archive:
        p.error("--confirmation requires --archive")
    if a.maps_only:
        print(maps_only(a.output, b, a.verify))
        return
    thresholds = offsets = None
    if a.placement:
        from . import precision_trial

        readers = precision_trial.Readers.load(a.confirmation, a.placement)
        thresholds = readers.thresholds
        offsets = readers.offsets
        cases = placements(a.archive, readers)
    elif a.confirmation:
        thresholds, key = confirm.limits(a.confirmation)
        cases = confirmed(a.archive, key, thresholds)
    else:
        cases = development() if a.development else selected(a.archive, b)
    episodes = []
    for name, kind, item, expected in cases:
        entry = export(
            a.output,
            name,
            kind,
            item,
            b.readers,
            b.model,
            b.limits,
            expected=expected,
            verify=a.verify,
            thresholds=thresholds,
            offsets=offsets,
        )
        print(entry, flush=True)
        episodes.append(entry)
    print(index(a.output, episodes, a.verify))


if __name__ == "__main__":
    main()
