"""Replay matched fixed-terminal courses with write-once mechanical evidence."""

from __future__ import annotations
from dataclasses import asdict
from pathlib import Path
import argparse
import io
from time import perf_counter
import cv2
import numpy as np

from rover_replay.records import canonical, digest, natural, parse, seal
from trajectory_study import trials
from trajectory_study.simulate import TICKS
from terrain_forecast.corpus import chunks
from .models import ARMS, Suite
from . import surface

SEED = 307673
SIZES = {"test": 256, "lag": 192, "higher": 256, "poor_view": 192, "combined": 256}
VERSION = "fixed-corridor-1"


def sources():
    from rover_replay import records, clock, stereo_burst

    root = Path(__file__).resolve().parents[2]
    files = {
        "experiments/corridor_study": "models.py panel.py paths.py surface.py choice.py preflight.py experiment.py",
        "experiments/response_study": "predict.py estimate.py encoding.py kernels.py",
        "experiments/hazard_map": "world.py features.py predict.py analytic.py",
        "experiments/contact_study": "instrumented.py replay.py",
        "tools/corridor_sweep": "sweep.hpp binding.cpp CMakeLists.txt",
    }
    refs = trials.sources()
    for folder, names in files.items():
        for name in names.split():
            key = f"{folder}/{name}"
            refs[key] = digest((root / key).read_bytes())
    for mod in (records, clock, stereo_burst):
        f = Path(mod.__file__)
        refs["rover_replay/" + f.name] = digest(f.read_bytes())
    return refs


def spec(part, groups, chunk, seed, assets, settings):
    from mujoco import mj_versionString

    if part not in SIZES or set(assets) != {
        "prior",
        "wheels",
        "rolling",
        "rolling_height",
        "contour",
        "geometry",
    }:
        raise ValueError("corridor study inputs")
    if any(type(value) is not str or len(value) != 64 for value in assets.values()):
        raise ValueError("model identity")
    return dict(
        format=VERSION,
        scope="synthetic",
        seed=natural(seed, 0, 2**32 - 1),
        part=part,
        groups=natural(groups, 1, SIZES[part]),
        chunk=natural(chunk, 1, 8),
        arms=list(ARMS),
        settings=asdict(settings),
        models=assets,
        code=sources(),
        versions=dict(
            numpy=np.__version__, opencv=cv2.__version__, mujoco=mj_versionString()
        ),
    )


def draw_key(recipe, i):
    return f"fixed-{recipe['seed']}-{recipe['part']}-{i}"


def terminal_margin(c):
    """Diagnostic only. Distance from requested endpoint to nominal high terrain."""
    points = surface.chassis() + [c.route.length, c.route.offset]
    radii = np.r_[np.full(6, 0.025), np.full(6, 0.045)]
    gaps = []
    for rock in c.ground.patches:
        if rock.height >= 0.082:
            outside = abs(points - [rock.x, rock.y]) - [
                rock.half_length,
                rock.half_width,
            ]
            d = np.linalg.norm(np.maximum(outside, 0.0), axis=1)
            gaps.append(float(np.min(d - radii)))
    return min(gaps) if gaps else None


def capture(run):
    z = run.physical.trace
    return dict(
        poses=z.pose,
        commands=z.commands,
        intended=run.intended,
        end_twist=z.twist[-10:],
        tilt=z.tilt,
        low=z.normal.min(1) < 1.0,
        belly=z.belly,
        peak=run.contact.peak,
    )


def check(raw, n):
    dims = {
        "poses": (TICKS + 1, 3),
        "commands": (TICKS, 2),
        "intended": (TICKS + 1, 3),
        "end_twist": (10, 3),
        "tilt": (TICKS + 1,),
        "low": (TICKS + 1,),
        "belly": (TICKS + 1,),
        "peak": (TICKS, 11),
    }
    if set(raw) != set(dims):
        raise ValueError("corridor replay fields")
    for key, shape in dims.items():
        v = raw[key]
        if (
            v.shape != (n, len(ARMS), *shape)
            or not np.isfinite(v).all()
            or v.dtype != np.dtype("?" if key in ("low", "belly") else "f8")
        ):
            raise ValueError("corridor replay array " + key)
    if np.min(raw["peak"]) < 0 or not np.all(
        raw["poses"][:, :, 0] == raw["poses"][:, :1, 0]
    ):
        raise ValueError("invalid impact force or unpaired initial pose")


def scene(recipe, bank, i):
    c = trials.course(recipe["seed"], recipe["part"], i)
    report = {}
    data = []
    latest = None
    for name in ARMS:
        trial = bank.trial(c, name, draw_key(recipe, i))
        frame = digest(trial.initial_image.tobytes())
        if latest is not None and frame != latest:
            raise ValueError("unequal starting observations")
        latest = frame
        data.append(capture(trial))
        report[name] = dict(
            summary=trial.summary(), fingerprint=trials.fingerprint(trial.physical)
        )
    info = dict(
        index=i,
        reference=asdict(c.route),
        patches=len(c.ground.patches),
        goal_margin_m=terminal_margin(c),
        first=latest,
        arms=report,
    )
    return info, {k: np.stack([b[k] for b in data]) for k in data[0]}


def load(folder, e):
    data = (folder / e["name"]).read_bytes()
    if digest(data) != e["sha256"]:
        raise ValueError("changed mechanical evidence")
    with np.load(io.BytesIO(data), allow_pickle=False) as z:
        raw = dict(z)
    check(raw, e["count"])
    return raw


def manifest_entry(folder, recipe, first, n, name):
    raw = (folder / Path(name).with_suffix(".json")).read_bytes()
    info = parse(raw)
    wanted = dict(
        first=first,
        count=n,
        name=name,
        recipe=digest(canonical(recipe)),
        sha256=info["sha256"],
        rows=info["rows"],
    )
    if (
        raw != canonical(wanted)
        or len(info["rows"]) != n
        or [r["index"] for r in info["rows"]] != list(range(first, first + n))
        or any(set(r["arms"]) != set(ARMS) for r in info["rows"])
    ):
        raise ValueError("changed corridor index")
    return wanted


def write(root, recipe, bank, *, verify=False, progress=None):
    if recipe != spec(
        recipe["part"],
        recipe["groups"],
        recipe["chunk"],
        recipe["seed"],
        bank.identities,
        bank.settings,
    ):
        raise ValueError("different corridor setup")

    def save(path, blob):
        if verify:
            if path.read_bytes() != blob:
                raise ValueError("corridor replay mismatch " + path.name)
        else:
            seal(path, blob)

    folder = root / recipe["part"]
    save(folder / "recipe.json", canonical(recipe))
    parts = []
    t = perf_counter()
    for first, n, name in chunks(recipe):
        entry = folder / Path(name).with_suffix(".json")
        if verify or not entry.is_file():
            records = [scene(recipe, bank, i) for i in range(first, first + n)]
            raw = {k: np.stack([a[k] for _, a in records]) for k in records[0][1]}
            check(raw, n)
            buf = io.BytesIO()
            np.savez_compressed(buf, **raw)
            payload = buf.getvalue()
            meta = dict(
                first=first,
                count=n,
                name=name,
                recipe=digest(canonical(recipe)),
                sha256=digest(payload),
                rows=[r for r, _ in records],
            )
            save(folder / name, payload)
            save(entry, canonical(meta))
        item = manifest_entry(folder, recipe, first, n, name)
        if not verify:
            load(folder, item)
        parts.append(digest(canonical(item)))
        if progress:
            progress(
                f"{recipe['part']} {first + n}/{recipe['groups']} after {perf_counter() - t:.2f}s"
            )
    meta = canonical(dict(recipe=recipe, chunks=parts))
    save(folder / "manifest.json", meta)
    return digest(meta)


def inventory(root, part):
    from .choice import Settings

    if part not in SIZES:
        raise ValueError("unknown fixed-goal partition")
    folder = root / part
    raw = (folder / "manifest.json").read_bytes()
    doc = parse(raw)
    r = doc["recipe"]
    wanted = spec(
        part, r["groups"], r["chunk"], r["seed"], r["models"], Settings(**r["settings"])
    )
    if canonical(wanted) != (folder / "recipe.json").read_bytes() or canonical(
        r
    ) != canonical(wanted):
        raise ValueError("corridor source changed")
    items = [manifest_entry(folder, wanted, *entry) for entry in chunks(wanted)]
    signatures = [digest(canonical(a)) for a in items]
    if raw != canonical(dict(recipe=wanted, chunks=signatures)):
        raise ValueError("corridor entry order or digest")
    return wanted, items, digest(raw)


def main():
    cv2.setNumThreads(1)
    p = argparse.ArgumentParser(description=__doc__)
    for name in ("prior", "wheels", "response", "surfaces", "destination"):
        p.add_argument(name, type=Path)
    p.add_argument("parts", nargs="+", choices=SIZES)
    p.add_argument("--count", type=int)
    p.add_argument("--seed", type=int, default=SEED)
    p.add_argument("--chunk", type=int, default=4)
    p.add_argument("--portable", action="store_true")
    p.add_argument("--verify", action="store_true")
    a = p.parse_args()
    suite = Suite.load(a.prior, a.wheels, a.response, a.surfaces, native=not a.portable)
    for part in a.parts:
        count = SIZES[part] if a.count is None else a.count
        recipe = spec(part, count, a.chunk, a.seed, suite.identities, suite.settings)
        print(
            write(
                a.destination,
                recipe,
                suite,
                verify=a.verify,
                progress=lambda x: print(x, flush=True),
            ),
            flush=True,
        )


if __name__ == "__main__":
    main()
