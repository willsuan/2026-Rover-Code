"""Evaluate frozen grasp readers with measured registration and range checks."""

from __future__ import annotations

import argparse
from dataclasses import asdict, dataclass, replace
from pathlib import Path

import cv2 as cv
import mujoco
import numpy as np
from active_grasp import (
    archive as A,
    calibrate as camera,
    precise as P,
    precision_trial as Q,
)
from grasp_revisit import trial as T
from rover_replay.records import canonical, digest, natural
from study_io.blocks import Archive

from . import calibrate as C, fixture as F, measure as M, plane

SIZES = dict(target=144, negative=72)
START = 1287120000
PILOT = 1287125000
CONDITIONS = ("nominal", "common", "moved_plate", "tilt")
METHODS = (
    "nominal",
    "nominal_checked",
    "nominal_plane",
    "common_raw",
    "common_check_only",
    "common_aligned",
    "common_one_eye",
    "common_strict",
    "common_plane",
    "moved_unchecked",
    "moved_checked",
    "tilt_raw",
    "tilt_checked",
    "tilt_plane",
)
VETO = {
    "nominal_plane": "nominal_checked",
    "common_check_only": "common_raw",
    "common_strict": "common_aligned",
    "common_plane": "common_aligned",
    "tilt_plane": "tilt_checked",
}
EVENTS = (*Q.EVENTS, "registration_hold", "mechanical_refusal", "other_failure")


def fixture(part, i, pilot=False):
    natural(i, 0, (12 if pilot else SIZES[part]) - 1)
    seed = (PILOT if pilot else START) + list(SIZES).index(part) * 1000 + i
    return replace(
        A.fixture("mixed" if part == "target" else "negative", i, pilot), seed=seed
    )


@dataclass(frozen=True)
class Readers:
    grip: Q.Readers
    registration: C.Limits


@dataclass(frozen=True)
class Configuration:
    cameras: list | None
    reason: str = ""
    depth_window: bool = False


def changed(cameras, evidence):
    if evidence.candidate is None:
        return Configuration(None, evidence.reason)
    return Configuration([F.shift(v, evidence.candidate) for v in cameras])


def configurations(cameras, images, depth, limits):
    """Input is reported calibration and measured sensor data only."""
    audits = {}
    solutions = {}
    for key in CONDITIONS:
        views, evidence = M.inspect(cameras[key], images[key])
        audits[key] = dict(
            measurement=asdict(evidence),
            images=[digest(im.tobytes()) for im in images[key]],
        )
        solutions[key] = changed(cameras[key], evidence)
        if key == "common":
            one = M.assess(views, monocular=True)
            audits[key]["one_eye"] = asdict(one)
            audits[key]["radius_mm"] = limits.radius(evidence)
            solutions["one"] = changed(cameras[key], one)
            solutions["check"] = (
                Configuration(cameras[key])
                if evidence.decision == "consistent"
                else Configuration(None, "registration_review")
            )
            solutions["strict"] = (
                solutions[key]
                if limits.strict(evidence) or evidence.candidate is None
                else Configuration(None, "registration_radius")
            )
        if key == "moved_plate":
            plate = M.assess(views, witnesses=False)
            audits[key]["plate_only"] = asdict(plate)
            solutions["plate"] = changed(cameras[key], plate)
    plans = dict(
        nominal=Configuration(cameras["nominal"]),
        nominal_checked=solutions["nominal"],
        common_raw=Configuration(cameras["common"]),
        common_aligned=solutions["common"],
        common_check_only=solutions["check"],
        common_one_eye=solutions["one"],
        common_strict=solutions["strict"],
        moved_unchecked=solutions["plate"],
        moved_checked=solutions["moved_plate"],
        tilt_raw=Configuration(cameras["tilt"]),
        tilt_checked=solutions["tilt"],
    )
    # The plane only vetoes. Compute it in the reported frame before applying
    # any candidate planar change. No later depth frame can enter this check.
    for key in ("nominal", "common", "tilt"):
        raw = plane.check(cameras[key], depth)
        audits[key]["planes"] = [asdict(p) for p in raw]
        selected = solutions[key]
        if selected.cameras is not None and not plane.passed(raw):
            selected = Configuration(None, "plane_rejected", depth_window=True)
        plans[key + "_plane"] = selected
    missing = depth.copy()
    missing[1] = np.nan
    for label, faulty in (
        ("ranges_high", depth + np.float32(0.006)),
        ("one_depth", missing),
    ):
        audits[label] = dict(
            planes=[asdict(v) for v in plane.check(cameras["nominal"], faulty)]
        )
    if set(plans) != set(METHODS):
        raise ValueError("missing reported configuration")
    return plans, audits


def alternate_inputs(actual, seed):
    """All injected transforms and all auxiliary rendering live outside the fit."""
    normal = F.pair(seed, "nominal", actual)
    moved = F.pair(seed, "moved_plate", actual)
    images = {k: moved if k == "moved_plate" else normal for k in CONDITIONS}
    cameras = {k: F.reported(actual, seed, k) for k in CONDITIONS}
    return cameras, images


def observed(spec, rgb, depth, plans, grip):
    decisions, bindings, cache = {}, {}, {}
    for name in METHODS:
        config = plans[name]
        if config.cameras is None:
            bindings[name] = None
            continue
        # New IDs bind the revised calibration to the original image bytes.
        trial_spec = F.replace_spec(spec, config.cameras)
        identity = bindings[name] = digest(canonical(trial_spec))
        if identity not in cache:
            result = P.inspect(
                trial_spec, rgb, depth, grip.bundle, grip.thresholds, grip.offsets
            )
            cache[identity] = result.choices["placed"]
        decisions[name] = cache[identity]
    return decisions, bindings


def held(config):
    if config.cameras is not None or not config.reason:
        raise ValueError("invalid registration hold")
    return dict(
        proposed=False,
        selected=False,
        mechanical=False,
        verified=False,
        visible=None,
        wrong_tool=False,
        unintended_contact=False,
        proposal=None,
        landing=None,
        outcome=config.reason,
        frames=5 if config.depth_window else 0,
    )


def outcome(value, pick):
    release = value["verified"]
    attempted = value["mechanical"]
    contact = value["unintended_contact"]
    lost = value.get("reason") == "lost_grip"
    site = (
        None
        if pick is None or not pick.proposed
        else digest(canonical(asdict(pick.choice.pick)))
    )
    point = list(pick.landing.offset_m) if site is not None else None
    return dict(
        **value,
        lost=lost,
        site=site,
        landing_xy=point,
        registration_hold=pick is None,
        mechanical_refusal=value["proposed"]
        and not value["wrong_tool"]
        and not attempted,
        other_failure=attempted and not (contact or lost or release),
        **{k: release and value["error_m"] <= limit for k, limit in Q.TARGETS.items()},
    )


def evaluate(i, item, readers):
    spec, rgb, z = camera.unpack(item)
    configurations_in, images = alternate_inputs(spec["cameras"], item.seed)
    plans, audits = configurations(
        configurations_in, images, z[:, :5], readers.registration
    )
    decisions, bindings = observed(spec, rgb, z, plans, readers.grip)
    # Only the simulator may see the label, scene geometry or physical settings.
    values = T.score(item, decisions, profile=A.previous.PROFILE)
    outcomes = {
        name: outcome(values[name], decisions[name])
        if name in decisions
        else outcome(held(plans[name]), None)
        for name in METHODS
    }
    row = dict(
        index=i,
        scene=asdict(item),
        capture=digest(canonical(spec)),
        input=spec["sha256"],
        bindings=bindings,
        audits=audits,
        outcomes=outcomes,
    )
    return row, (decisions, plans, images, rgb, z, configurations_in)


def validate_outcome(d, negative):
    active = d["proposed"] and not negative
    mechanical = d["mechanical"]
    incident = d["unintended_contact"]
    lost = d["lost"]
    if active != ("physical" in d) or mechanical != ("witness" in d):
        raise ValueError("incomplete transfer or witness")
    verified = (
        active
        and mechanical
        and d["visible"] is True
        and not incident
        and d["physical"] == "verified"
        and d["witness"] == "verified"
    )
    if (
        any(type(d[k]) is not bool for k in EVENTS)
        or d["proposed"] != (d["outcome"] == "observed")
        or d["proposed"] != d["selected"]
        or d["wrong_tool"] != (negative and d["proposed"])
        or d["registration_hold"]
        and d["proposed"]
        or d["frames"] not in ((0, 5) if d["registration_hold"] else (5, 9))
        or active != ("transfer" in d)
        or any(
            (d[k] is not None) != d["proposed"]
            for k in ("site", "landing_xy", "proposal")
        )
        or mechanical != ("evidence" in d)
        or mechanical
        and not active
        or d["mechanical_refusal"] != (active and not mechanical)
        or d["verified"] != verified
        or verified
        and lost
        or lost != (d.get("reason") == "lost_grip")
        or incident
        != (
            d.get("obstacle_hit") is not None
            or d.get("reason") in ("pad_hit_table", "pad_hit_other_part")
        )
        or (incident or lost)
        and not active
        or d["other_failure"] != (mechanical and not (verified or lost or incident))
        or any(
            d[k] != (verified and d["error_m"] <= bound)
            for k, bound in Q.TARGETS.items()
        )
    ):
        raise ValueError("invalid physical outcome")


def vector(row):
    values = row["outcomes"]
    if (
        set(values) != set(METHODS)
        or set(row["bindings"]) != set(METHODS)
        or row["bindings"]["nominal"] != row["capture"]
        or any(
            row["audits"][k]["images"] != row["audits"]["nominal"]["images"]
            for k in ("common", "tilt")
        )
    ):
        raise ValueError("different reported comparison")
    seen = {}
    for name, d in values.items():
        validate_outcome(d, row["scene"]["label"] != "pick")
        binding = row["bindings"][name]
        if d["registration_hold"] != (binding is None):
            raise ValueError("unbound proposal")
        if binding is not None and seen.setdefault(binding, d) != d:
            raise ValueError("unequal executions for identical evidence")
        if name in VETO and not d["registration_hold"] and d != values[VETO[name]]:
            raise ValueError("veto changed the grip")
    return np.asarray([[values[k][e] for e in EVENTS] for k in METHODS], np.uint8)


def generate(part, i, readers, pilot):
    row, _ = evaluate(i, fixture(part, i, pilot), readers)
    return row, dict(events=vector(row))


def validate(arrays, n):
    y = arrays["events"]
    if (
        set(arrays) != {"events"}
        or y.shape != (n, len(METHODS), len(EVENTS))
        or y.dtype != np.uint8
        or y.max() > 1
    ):
        raise ValueError("invalid physical events")


def repository(folder, part, readers, pilot):
    recipe = dict(
        format="two-camera-registration-trials-v1",
        scope="synthetic",
        approval=False,
        pilot=pilot,
        part=part,
        groups=12 if pilot else SIZES[part],
        chunk=3 if pilot else 6,
        methods=list(METHODS),
        events=list(EVENTS),
        profile=A.previous.PROFILE.sha256,
        grip=readers.grip.key,
        registration=readers.registration.key,
        prior=A.code(),
        sources={
            m.__name__: digest(Path(m.__file__).read_bytes())
            for m in (C, F, M, plane, P, Q)
        },
        experiment=digest(Path(__file__).read_bytes()),
        numpy=np.__version__,
        opencv=cv.__version__,
        mujoco=mujoco.mj_versionString(),
    )
    return Archive(folder / part, recipe, validate)


def load(folder, part, readers, pilot=False):
    repo = repository(folder, part, readers, pilot)
    rows = []
    for i, (row, data) in enumerate(repo.read()):
        if row["scene"] != asdict(fixture(part, i, pilot)) or not np.array_equal(
            data["events"], vector(row)
        ):
            raise ValueError("changed setup or result")
        rows.append(row)
    return rows, repo.inventory()[1]


def arguments(p):
    p.add_argument("limits", type=Path)
    p.add_argument("root", type=Path)
    src = Path(Q.__file__).parent
    p.add_argument("--thresholds", type=Path, default=src / "confirmation.json")
    p.add_argument("--offsets", type=Path, default=src / "offsets.json")
    p.add_argument("--pilot", action="store_true")
    p.add_argument("--verify", action="store_true")


def readers(a):
    cv.setNumThreads(1)
    return Readers(
        Q.Readers.load(a.thresholds, a.offsets), C.Limits.read(a.limits, a.pilot)
    )


def main():
    p = argparse.ArgumentParser(description=__doc__)
    arguments(p)
    p.add_argument("parts", nargs="+", choices=tuple(SIZES))
    a = p.parse_args()
    bundle = readers(a)
    for part in a.parts:
        repo = repository(a.root, part, bundle, a.pilot)
        key = repo.publish(
            lambda i: generate(part, i, bundle, a.pilot),
            verify=a.verify,
            progress=lambda n, t: print(
                part, n, repo.recipe["groups"], round(t, 1), flush=True
            ),
        )
        rows, identity = load(a.root, part, bundle, a.pilot)
        if identity != key:
            raise ValueError("changed archive")
        print(part, key, len(rows), flush=True)


if __name__ == "__main__":
    main()
