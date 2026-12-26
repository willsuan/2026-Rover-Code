"""Replay the same physical observation through bulk and scalar ray casting."""

from __future__ import annotations
import argparse
from dataclasses import dataclass
from pathlib import Path
import cv2 as cv
import numpy as np

from optical_release import trial as O, instrument as I, reader as R
from release_mixture import trial as T, reader as M
from release_reference import rays
from rover_replay.records import canonical, digest, natural
from study_io.blocks import Archive

ORIGINALS = {
    "calibration": R.issued()["calibration"],
    "optical_matched": "7da7b35372a9088ef46e86a2d8e1a9451c8cf8735ba320cce06e5df02281264a",
    "optical_appearance": "c38fe5abd29249120e96f4548c1b3778eaa2abe2867f32058334e98079884792",
    "optical_negative": "914c6f1fa50c2e8e7b92319245fec2aa89c909650dcb109b12de2c0de7e85c0b",
    "mixture_matched": "c28deec4f8176b0a5afde9e033a2e1dc11f3542dc2290a52ef437cadb0b284d1",
    "mixture_appearance": "324f004faacb3296b27007ff43299c166ea1bac7cd42a9da928af33ba834019a",
    "mixture_negative": "491ddb018ecc4d1524e32e91c1f640449d028aad568641c5020c987f2d84223c",
}


@dataclass(frozen=True)
class Inputs:
    readers: object
    limits: dict
    empirical: M.Empirical

    @classmethod
    def load(cls):
        return cls(O.E.Readers.load(), R.issued(), M.Empirical.issued())


def part(group):
    if group not in ORIGINALS:
        raise ValueError("unknown source study")
    return group.split("_")[-1]


def mixed(group):
    return group.startswith("mixture_")


def original(group, optical, mixture, b, pilot):
    if mixed(group):
        rows, key = T.load(
            mixture, part(group), b.readers, pilot, b.limits, b.empirical
        )
    else:
        rows, key = O.load(optical, part(group), b.readers, pilot)
    if not pilot and key != ORIGINALS[group]:
        raise ValueError("expected the published original archive")
    return rows, key


def sha(z):
    return digest(z.astype("<f4", copy=False).tobytes()) if z is not None else None


def pair(run, obs, eyes, item):
    args = (run.sim, obs.window, eyes, item.seed, item.style)
    return I.expose(*args), rays.expose(*args)


def acquire(item, choice, views, group, keys):
    """Pair exposure noise exactly. Altered views reuse the same underlying data."""
    eyes = views[0]["cameras"]
    run = I.launch(item, choice.release)
    complete = O.verified(run)
    if mixed(group):
        observation = T.follow(run, item.seed)
        old, new = pair(run, observation, eyes, item)
        yield T.BLIND, run, observation, eyes, old, new
        return
    settled = I.follow(run, item.seed, False) if complete else I.stopped(run)
    original = pair(run, settled, eyes, item)
    for key in keys:
        if not complete or key == "settled" or key in O.ALTERED:
            current, obs = run, settled
            old, new = original
        elif key == "pulse":
            current, obs = run, I.follow(run, item.seed, True)
            old, new = pair(current, obs, eyes, item)
        elif key in O.STOPPED:
            current = I.launch(item, choice.release, key)
            obs = I.stopped(current)
            old, new = pair(current, obs, eyes, item)
        else:
            raise ValueError("unknown exposure")
        cameras = eyes
        if key in O.ALTERED and old is not None:
            cameras, old = O.altered(eyes, old, item.seed, key)
            other, new = O.altered(eyes, new, item.seed, key)
            if cameras != other:
                raise ValueError("different camera transform")
        yield key, current, obs, cameras, old, new


def verify_repeat(expected, run, obs, eyes, old, visible, point):
    truth = I.labels(run, obs, point) if obs.window else None
    if truth and not visible:
        truth.update(settled=False, hit=False)
    if (
        expected["transfer"] != digest(canonical(run.result))
        or expected["witness"]
        != (digest(canonical(run.witness)) if run.witness else None)
        or expected["visible"] != visible
        or expected["truth"] != truth
        or expected["timestamps"] != obs.timestamps()
        or expected["slides"] != O.gripper(run.result.get("trace", ()), obs)
        or expected["force_n"]
        != (list(obs.force_n) if obs.force_n is not None else None)
        or expected["calibration"] != digest(canonical(eyes))
        or expected["depth"] != sha(old)
    ):
        raise ValueError("original observation or physical outcome changed")


def observation(eyes, old, new):
    if (old is None) != (new is None):
        raise ValueError("different camera availability")
    if new is None:
        return dict(depth=None, view=None, pixels=0, changed=0, over_mm=0)
    if old.shape != new.shape or old.shape != R.SHAPE:
        raise ValueError("different image shape")
    valid = np.isfinite(old) & np.isfinite(new)
    missing = np.isfinite(old) != np.isfinite(new)
    changed = missing | (valid & (old != new))
    over = missing | (valid & (np.abs(old - new) > 0.001))
    return dict(
        depth=sha(new),
        view=O.D.measure(eyes, new, ablations=True),
        pixels=int((valid | missing).sum()),
        changed=int(changed.sum()),
        over_mm=int(over.sum()),
    )


def evaluate(source, group, b, pilot, *, collect=False):
    index = source["index"]
    item = (T if mixed(group) else O).fixture(part(group), index, pilot)
    plan, choice, views = O.approach(item, b.readers)
    if (
        canonical(plan) != canonical(source["plan"])
        or digest(canonical(plan)) != source["receipt"]
    ):
        raise ValueError("pre-grip forecast or selection changed")
    keys = source["measurements"]
    camera = dict.fromkeys(keys)
    payload = {}
    if choice and item.label == "pick":
        visible = T.W.visible(item, choice.release.choice.pick.chosen)
        for key, run, obs, eyes, old, new in acquire(item, choice, views, group, keys):
            verify_repeat(keys[key], run, obs, eyes, old, visible, plan["marker_mm"])
            camera[key] = observation(eyes, old, new)
            if collect:
                payload[key] = (obs, eyes, old, new)
    return dict(
        index=index, original=source, scalar=camera, receipt=digest(canonical(camera))
    ), payload


def recover(row):
    old = row["original"]
    measured = {}
    for k, v in old["measurements"].items():
        replacement = row["scalar"][k]
        measured[k] = (
            dict(v, depth=replacement["depth"], view=replacement["view"]) if v else None
        )
    # Never export a review made on the other renderer's measurements.
    clean = {k: v for k, v in old.items() if k not in ("review", "seal")}
    return dict(clean, measurements=measured)


def vector(row, group, pilot, b):
    source = row["original"]
    camera = row["scalar"]
    if (
        row["index"] != source["index"]
        or set(camera) != set(source["measurements"])
        or row["receipt"] != digest(canonical(camera))
    ):
        raise ValueError("incomplete scalar comparison")
    for k, v in camera.items():
        expected = source["measurements"][k]
        if (v is None) != (expected is None):
            raise ValueError("different held request")
        if v:
            natural(v["pixels"], 0, int(np.prod(R.SHAPE)))
            natural(v["changed"], 0, v["pixels"])
            natural(v["over_mm"], 0, v["changed"])
            if (
                (v["view"] is None) != (expected["view"] is None)
                or (v["depth"] is None) != (expected["depth"] is None)
                or v["changed"] > 0
                and v["depth"] == expected["depth"]
            ):
                raise ValueError("different image evidence")
    scalar = recover(row)
    if mixed(group):
        old = T.vector(source, part(group), pilot, b.limits, b.empirical)
        v = scalar["measurements"][T.BLIND] or {}
        plan = scalar["plan"]
        review = T.freeze(
            plan["marker_mm"],
            plan["selection"],
            v.get("jaw"),
            v.get("view"),
            b.limits,
            b.empirical,
        )
        scalar.update(review=review, seal=digest(canonical(review)))
        new = T.vector(scalar, part(group), pilot, b.limits, b.empirical)
        old = old[None, :]
        new = new[None, :]
    else:
        old = O.vector(source, part(group), pilot)[:, 1:]
        new = O.vector(scalar, part(group), pilot)[:, 1:]
    keep = [i for i, k in enumerate(O.EVENTS) if k != "optical"]
    if not np.array_equal(old[:, keep], new[:, keep]):
        raise ValueError("new renderer changed a physical outcome")
    return np.stack((old, new))


def repository(folder, group, pilot, b):
    size = (T if mixed(group) else O).SIZES[part(group)]

    def check(arrays, n):
        m = 1 if mixed(group) else len(O.ALL)
        v = arrays["events"]
        if (
            set(arrays) != {"events"}
            or v.dtype != np.uint8
            or v.max() > 1
            or v.shape != (n, 2, m, len(O.EVENTS))
        ):
            raise ValueError("inconsistent event array")

    prior = (T if mixed(group) else O).repository(folder, part(group), b.readers, pilot)
    recipe = dict(
        format="receiving-ray-sensitivity-v1",
        scope="synthetic",
        approval=False,
        group=group,
        pilot=pilot,
        groups=12 if pilot else size,
        chunk=3 if pilot else 6,
        prior=prior.key,
        original=None if pilot else ORIGINALS[group],
        events=list(O.EVENTS),
        renderers=["bulk", "scalar"],
        trial=digest(Path(__file__).read_bytes()),
        scalar=digest(Path(rays.__file__).read_bytes()),
    )
    return Archive(folder / group, recipe, check)


def load(folder, group, pilot, b):
    src = repository(folder, group, pilot, b)
    rows = []
    for i, (row, data) in enumerate(src.read()):
        if row["index"] != i or not np.array_equal(
            vector(row, group, pilot, b), data["events"]
        ):
            raise ValueError("changed rendering summary")
        rows.append(row)
    return rows, src.inventory()[1]


def main():
    p = argparse.ArgumentParser(description=__doc__)
    O.arguments(p)
    p.add_argument("optical", type=Path)
    p.add_argument("mixture", type=Path)
    p.add_argument("groups", nargs="*", default=list(ORIGINALS))
    a = p.parse_args()
    cv.setNumThreads(1)
    b = Inputs.load()

    def generate(i):
        row, _ = evaluate(preceding[i], group, b, a.pilot)
        return row, dict(events=vector(row, group, a.pilot, b))

    for group in a.groups:
        preceding, _ = original(group, a.optical, a.mixture, b, a.pilot)
        src = repository(a.root, group, a.pilot, b)
        key = src.publish(
            generate,
            verify=a.verify,
            progress=lambda n, t: print(
                group, n, src.recipe["groups"], round(t, 1), flush=True
            ),
        )
        rows, current = load(a.root, group, a.pilot, b)
        if current != key or any(
            v["original"] != old for v, old in zip(rows, preceding, strict=True)
        ):
            raise ValueError("original archive differs")
        print(group, key, len(rows), flush=True)


if __name__ == "__main__":
    main()
