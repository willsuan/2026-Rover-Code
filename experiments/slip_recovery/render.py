"""Pair each simulation draw with a fixed sequence of camera conditions."""

from __future__ import annotations
from dataclasses import replace
from functools import lru_cache
from pathlib import Path
import argparse
import cv2
import numpy as np

from rover_replay.records import digest, parse, natural
from rover_dynamics.observations import relative
from study_io.blocks import Archive
from ground_motion import generate as G

from . import screen as S

VIEWS = ("normal", "bands", "dust", "soft")
EXTRA = ("gap", "raised", "pitch", "blind")
TUNE = ("dev", "cal")
ORDINARY = "ordinary"
PARTS = (
    tuple(f"{p}-{g}" for p in S.TRAIN for g in S.SETS)
    + tuple(f"{p}-{k}" for p in (*TUNE, *S.TEST) for k in VIEWS)
    + tuple(f"{p}-{k}" for p in S.TEST for k in EXTRA)
    + (ORDINARY,)
)
PLAIN = 491237


def choice(plan, name, j):
    cohort, style = name.split("-")
    n = plan["count"]
    if plan["part"] != cohort or name not in PARTS:
        raise ValueError("wrong sampling cohort")
    if cohort in S.TRAIN:
        natural(j, 0, n - 1)
        appearance = VIEWS[(j + S.TRAIN.index(cohort)) % len(VIEWS)]
        group = style
        slot = j
    else:
        natural(j, 0, 2 * n - 1)
        appearance = style
        group = S.SETS[j // n]
        slot = j % n
    return group, appearance, plan["examples"][group][slot]


def draw(plan, name, j, *, pilot=False):
    if name == ORDINARY:
        natural(j, 0, 3 if pilot else 511)
        return G.S.draw(PLAIN + int(pilot), "test", j)
    _, appearance, selected = choice(plan, name, j)
    seed = S.seed(plan["part"], pilot)
    if seed != plan["seed"] or plan["pilot"] != pilot:
        raise ValueError("mismatched sequence seed")
    # All repeated views share texture seed, IMU noise and control requests.
    source = (
        appearance
        if appearance in ("bands", "dust", "soft", "gap", "blind")
        else "compound"
    )
    c = G.S.draw(seed + 40000, source, selected["original"])
    m = c.optical.mount
    if appearance == "raised":
        m = replace(m, vertical_m=m.vertical_m + 0.05)
    if appearance == "pitch":
        m = replace(m, pitch=m.pitch + 0.045)
    return replace(c, seed=seed, optical=replace(c.optical, mount=m))


def selected(root, name, pilot, *, full=False):
    if name == ORDINARY:
        return None, None
    cohort = name.split("-")[0]
    if full:
        return S.publish(root, cohort, pilot=pilot, verify=True)
    raw = (root / cohort / "selection.json").read_bytes()
    doc = parse(raw)
    if (
        doc["format"] != "slip-search-1"
        or doc["scope"] != "synthetic"
        or doc["seed"] != S.seed(cohort, pilot)
        or doc["pilot"] != pilot
        or doc["count"] != (2 if pilot else S.TAKE)
        or doc["part"] != cohort
        or doc["code"] != digest(Path(S.__file__).read_bytes())
    ):
        raise ValueError("wrong low-progress selection")
    return doc, digest(raw)


def repository(root, name, key, *, pilot=False):
    if name not in PARTS or (name == ORDINARY) != (key is None):
        raise ValueError("unknown low-progress image selection")
    n = 2 if pilot else S.TAKE
    count = (
        (4 if pilot else 512)
        if name == ORDINARY
        else n
        if name.split("-")[0] in S.TRAIN
        else 2 * n
    )
    template = G.repository(root, "test", pilot=pilot).recipe
    code = {
        **template["code"],
        "search": digest(Path(S.__file__).read_bytes()),
        "render": digest(Path(__file__).read_bytes()),
    }
    recipe = dict(
        format="slip-views-1",
        pilot=pilot,
        scope="synthetic",
        groups=count,
        chunk=2 if pilot else 8,
        part=name,
        selection=key,
        code=code,
        versions=template["versions"],
    )
    return Archive(root / name, recipe, G.validate)


def collector(root, name, plan, *, pilot=False):
    if name != ORDINARY:
        path = root / plan["part"]
        entries = {
            t["offset"]: t
            for t in parse((path / "manifest.json").read_bytes())["chunks"]
        }

        @lru_cache(maxsize=8)
        def read(i):
            return S.dynamics.load_chunk(path, entries[i])

    def collect(j):
        c = draw(plan, name, j, pilot=pilot)
        row, x = G.collect(c)
        if name == ORDINARY:
            return dict(row, original=j, group=ORDINARY), x
        group, style, selected = choice(plan, name, j)
        offset, slot = divmod(c.index, 64)
        block = read(offset * 64)
        pose = block["pose"][slot : slot + 1].astype(float)
        expected = relative(pose[:, 5::5], pose[:, 0])[0]
        if (
            S.identify(block, slot) != selected["physics"]
            or not np.array_equal(block["commands"][slot, ::5], x["raw"][:, :2])
            or not np.allclose(x["truth"], expected, rtol=0, atol=1.0e-6)
        ):
            raise ValueError("renderer did not reproduce searched drive")
        return dict(row, original=c.index, index=j, group=group, variant=style), x

    return collect


def run(search, root, name, *, pilot=False, verify=False):
    plan, key = selected(search, name, pilot, full=True)
    folder = repository(root, name, key, pilot=pilot)
    count = folder.recipe["groups"]
    return folder.publish(
        collector(search, name, plan, pilot=pilot),
        verify=verify,
        progress=lambda n, t: print(name, n, count, round(t, 2), flush=True),
    )


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("search", type=Path)
    p.add_argument("out", type=Path)
    p.add_argument("parts", choices=PARTS, nargs="+")
    p.add_argument("--pilot", action="store_true")
    p.add_argument("--verify", action="store_true")
    args = p.parse_args()
    cv2.setNumThreads(1)
    cv2.setRNGSeed(30)
    for name in args.parts:
        print(
            name,
            run(args.search, args.out, name, pilot=args.pilot, verify=args.verify),
            flush=True,
        )


if __name__ == "__main__":
    main()
