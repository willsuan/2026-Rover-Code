"""Immutable, independently replayable closed-loop trial records."""

from __future__ import annotations

import argparse
from dataclasses import asdict, replace
from hashlib import sha256
import io
from pathlib import Path
from time import perf_counter

import numpy as np

from rover_replay.records import canonical, digest, natural, parse, seal
from .course import PARTS, course
from .planner import POLICIES, Predictors, Search
from .route import Gains
from .simulate import TICKS, evaluate

ARMS = (*POLICIES, "sampling")
GAINS = Gains(2.0, 5.0, 2.6, 2.05, 0.20)
SEARCH = Search(
    method="least_squares",
    speed_std=0.06,
    turn_std=0.09,
    smooth=0.02,
    yaw=0.45,
    terminal=0.90,
    damping=0.018,
    step=0.045,
)
SPLITS = {"test": 384, "lag": 128, "higher": 128, "poor_view": 128, "combined": 128}
VERSION = "six-wheel-tracking-1"


def attempt(c, name, bank, *, retain=False):
    if name not in ARMS:
        raise ValueError("unknown arm")
    sampling = name == "sampling"
    return evaluate(
        c,
        "adaptive" if sampling else name,
        bank,
        gains=GAINS,
        search=replace(SEARCH, method="sampling") if sampling else SEARCH,
        retain=retain,
    )


def fingerprint(run):
    """Hash the full mechanical trace and all intermediate decisions."""
    h = sha256()

    def add(a):
        v = np.ascontiguousarray(a)
        h.update(canonical([v.dtype.str, list(v.shape)]))
        h.update(v.tobytes())

    for key, v in vars(run.trace).items():
        h.update(key.encode())
        add(v)
    for event in run.events:
        d = event.decision
        add(event.measured)
        add(d.requests)
        if d.predicted is not None:
            add(d.predicted)
        h.update(
            canonical([event.at, d.objective, d.supported, d.missing, d.candidates])
        )
    add(run.target)
    h.update(canonical([run.held_at, run.reason]))
    return h.hexdigest()


def sources():
    from rover_replay import ground

    project = Path(__file__).resolve().parents[2]
    files = {
        "experiments/trajectory_study": [
            "course.py",
            "planner.py",
            "route.py",
            "simulate.py",
            "trials.py",
        ],
        "experiments/rover_dynamics": [
            "episodes.py",
            "scene.py",
            "run.py",
            "observations.py",
            "scores.py",
            "features.py",
            "motion.py",
            "predict.py",
            "response.py",
            "snapshot.py",
            "placeholder.json",
        ],
        "experiments/terrain_forecast": [
            "fork.py",
            "dataset.py",
            "native.py",
            "observer.py",
            "tracks.py",
            "preview.py",
            "linear.py",
            "predict.py",
            "sensor.py",
        ],
        "tools/stereo_preview": [
            "sampling.hpp",
            "projection.hpp",
            "binding.cpp",
            "CMakeLists.txt",
        ],
    }
    result = {
        str(Path(folder) / name): digest((project / folder / name).read_bytes())
        for folder, names in files.items()
        for name in names
    }
    result["rover_replay/ground.py"] = digest(Path(ground.__file__).read_bytes())
    return result


def specification(bank, split, *, native, seed, count, chunk):
    import mujoco as mj

    if split not in PARTS or type(native) is not bool:
        raise ValueError("trial configuration")
    return dict(
        format=VERSION,
        scope="synthetic-tracking",
        split=split,
        seed=natural(seed, 0, 2**32 - 1),
        count=natural(count, 1, 2000),
        chunk=natural(chunk, 1, 16),
        arms=list(ARMS),
        gains=asdict(GAINS),
        search=asdict(SEARCH),
        source=sources(),
        motion=bank.motion.identity,
        corrections={k: v.identity for k, v in bank.corrections.items()},
        numpy=np.__version__,
        physics=mj.mj_versionString(),
        native_projection=native,
    )


def chunks(spec):
    size = natural(spec["count"], 1, 2000)
    step = natural(spec["chunk"], 1, 16)
    for first in range(0, size, step):
        yield first, min(step, size - first), f"block-{first:04d}"


def simulate(bank, spec, first, count):
    table = []
    plans = np.empty((count, len(ARMS), TICKS, 2), np.float32)
    poses = np.empty((count, len(ARMS), TICKS + 1, 3))
    reference = np.empty((count, TICKS + 1, 3))
    for j in range(count):
        index = j + first
        c = course(spec["seed"], spec["split"], index)
        records = {}
        for k, name in enumerate(ARMS):
            try:
                result = attempt(c, name, bank)
            except (ValueError, RuntimeError) as ex:
                raise RuntimeError(f"trial {index}, {name}: {ex}") from ex
            plans[j, k] = result.trace.commands
            poses[j, k] = result.trace.pose
            if not k:
                reference[j] = result.target
            elif not np.array_equal(result.target, reference[j]):
                raise ValueError("mismatched reference trajectory")
            records[name] = dict(
                metrics=result.metrics(),
                digest=fingerprint(result),
                hold_tick=result.held_at,
                reason=result.reason,
            )
        table.append(
            dict(
                index=index,
                reference=asdict(c.route),
                patches=len(c.ground.patches),
                arms=records,
            )
        )
    raw = io.BytesIO()
    np.savez_compressed(raw, commands=plans, poses=poses, reference=reference)
    return raw.getvalue(), table


def validate(folder, identity, first, count, basename):
    path = folder / (basename + ".json")
    data = path.read_bytes()
    record = parse(data)
    if (
        record["recipe"] != identity
        or record["first"] != first
        or len(record["rows"]) != count
        or record["traces"] != digest((folder / (basename + ".npz")).read_bytes())
    ):
        raise ValueError("closed-loop record identity")
    for j, row in enumerate(record["rows"]):
        if row["index"] != j + first or set(row["arms"]) != set(ARMS):
            raise ValueError("incomplete action panel")
    return dict(name=basename, first=first, count=count, digest=digest(data))


def run(folder, bank, spec, *, verify=False, progress=None):
    folder = Path(folder) / spec["split"]

    def publish(name, raw):
        path = folder / name
        if verify:
            if path.read_bytes() != raw:
                raise ValueError("replayed record changed: " + name)
        else:
            seal(path, raw)

    recipe = canonical(spec) + b"\n"
    publish("recipe.json", recipe)
    identity = digest(recipe)
    parts = []
    for start, n, name in chunks(spec):
        if verify or not (folder / (name + ".json")).exists():
            raw, attempts = simulate(bank, spec, start, n)
            publish(name + ".npz", raw)
            row = dict(recipe=identity, first=start, traces=digest(raw), rows=attempts)
            publish(name + ".json", canonical(row) + b"\n")
        parts.append(validate(folder, identity, start, n, name))
        if progress:
            progress(start + n, spec["count"])
    manifest = canonical(dict(recipe=spec, blocks=parts)) + b"\n"
    publish("manifest.json", manifest)
    return digest(manifest)


def inventory(root, split):
    folder = Path(root) / split
    raw = (folder / "manifest.json").read_bytes()
    index = parse(raw)
    r = index["recipe"]
    recipe = canonical(r) + b"\n"
    if (
        r["format"] != VERSION
        or r["scope"] != "synthetic-tracking"
        or r["split"] != split
        or r["arms"] != list(ARMS)
        or (folder / "recipe.json").read_bytes() != recipe
        or index["blocks"]
        != [validate(folder, digest(recipe), *chunk) for chunk in chunks(r)]
    ):
        raise ValueError("trial panel mismatch")
    return r, index["blocks"], digest(raw)


def read(root, split, entry):
    stem = Path(root) / split / entry["name"]
    data = stem.with_suffix(".json").read_bytes()
    record = parse(data)
    raw = stem.with_suffix(".npz").read_bytes()
    if digest(data) != entry["digest"] or digest(raw) != record["traces"]:
        raise ValueError("trajectory archive")
    with np.load(io.BytesIO(raw), allow_pickle=False) as z:
        table = dict(z)
    n = entry["count"]
    shape = dict(
        commands=(n, len(ARMS), TICKS, 2),
        poses=(n, len(ARMS), TICKS + 1, 3),
        reference=(n, TICKS + 1, 3),
    )
    if set(shape) != set(table) or any(
        v.shape != shape[k] or not np.isfinite(v).all() for k, v in table.items()
    ):
        raise ValueError("trajectory values")
    return record["rows"], table


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("motion", type=Path)
    p.add_argument("vision", type=Path)
    p.add_argument("folder", type=Path)
    p.add_argument("split", choices=PARTS)
    p.add_argument("--count", type=int)
    p.add_argument("--seed", type=int, default=54713)
    p.add_argument("--chunk", type=int, default=4)
    p.add_argument("--native", action="store_true")
    p.add_argument("--verify", action="store_true")
    a = p.parse_args()
    count = SPLITS.get(a.split, 4) if a.count is None else a.count
    bank = Predictors.load(POLICIES, a.motion, a.vision, native=a.native)
    settings = specification(
        bank, a.split, native=a.native, seed=a.seed, count=count, chunk=a.chunk
    )
    clock = perf_counter()

    def progress(at, total):
        print(f"{a.split} {at}/{total} after {perf_counter() - clock:.1f}s", flush=True)

    print(run(a.folder, bank, settings, verify=a.verify, progress=progress))


if __name__ == "__main__":
    main()
