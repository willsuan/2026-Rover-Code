"""Project passive measurements along motion-only estimates and pair labels later."""

from __future__ import annotations

import argparse
from dataclasses import dataclass, fields
import io
from pathlib import Path
import time

import numpy as np

from rover_dynamics.observations import History
from rover_dynamics.predict import Model
from rover_replay.records import canonical, digest, parse, seal

from .corpus import catalog, read
from .preview import preview
from .tracks import tracks


@dataclass(frozen=True)
class Driving:
    """Each row contains only features available at the start of a forecast."""

    sensors: np.ndarray  # [B,20,6,5,3,2] current stereo along predicted motion
    dynamics: np.ndarray  # [B,20,8] plan, body twist and expected local response
    baseline: np.ndarray  # [B,20,3] predicted pose
    observed: np.ndarray  # [B] valid initial plane observation

    def take(self, index):
        return Driving(*(getattr(self, f.name)[index] for f in fields(self)))

    def validate(self):
        n = len(self.sensors)
        if (
            not n
            or self.sensors.shape != (n, 20, 6, 5, 3, 2)
            or self.dynamics.shape != (n, 20, 8)
            or self.baseline.shape != (n, 20, 3)
            or self.observed.shape != (n,)
            or self.observed.dtype != np.bool_
            or not all(
                a.dtype == np.float32 and np.isfinite(a).all()
                for a in (self.sensors, self.dynamics, self.baseline)
            )
            or np.max(abs(self.sensors[..., 0])) > 0.25
            or np.min(self.sensors[..., 1]) < 0
            or np.max(self.sensors[..., 1]) > 1
            or np.any(self.sensors[~self.observed])
        ):
            raise ValueError("forecast input layout")


@dataclass(frozen=True)
class Cases:
    x: Driving
    path: np.ndarray
    tilt: np.ndarray
    contact: np.ndarray
    groups: int
    plans: int
    split: str
    fingerprint: str
    base_model: str

    def grouped(self, array):
        """Return [independent drive, terrain, action plan, ...]."""
        if len(array) != self.groups * 3 * self.plans:
            raise ValueError("outcome count")
        return array.reshape(self.groups, 3, self.plans, *array.shape[1:])


def construct(model, history, plans, disparity):
    """No argument for ground truth, future readings or terrain definitions."""
    g = len(history.actions)
    if (
        plans.ndim != 4
        or plans.shape[0] != g
        or not plans.shape[1]
        or plans.shape[2:] != (20, 2)
        or disparity.ndim != 4
        or disparity.shape[0] != g
        or not disparity.shape[1]
    ):
        raise ValueError("mismatched terrain rolls")
    p = plans.shape[1]
    b = disparity.shape[1]
    context = model.condition(history)
    trajectories = []
    dynamics = []
    for i in range(p):
        estimate = context.predict(plans[:, i])
        trajectories.append(estimate.path)
        dynamics.append(
            np.concatenate([plans[:, i], estimate.twist, estimate.measured], axis=-1)
        )

    def expand(values):
        a = np.stack(values, axis=1).astype("f4")
        return np.repeat(a[:, None], b, axis=1).reshape(g * b * p, *a.shape[2:])

    baseline = expand(trajectories)
    dyn = expand(dynamics)
    scenes = [preview(d) for d in disparity.reshape(g * b, *disparity.shape[2:])]
    terrain = np.repeat(np.stack([v.field for v in scenes]), p, axis=0)
    sensors = tracks(terrain, baseline)
    observed = np.repeat(np.array([not v.reason for v in scenes]), p)
    result = Driving(sensors, dyn, baseline, observed)
    result.validate()
    return result


def project(model, batch):
    # Pass only present observations and action plans into the projector.
    history = History(batch["past"], batch["encoder"], batch["gyro"])
    x = construct(model, history, batch["plans"], batch["disparity"])
    n = len(x.sensors)
    return dict(
        sensors=x.sensors,
        dynamics=x.dynamics,
        baseline=x.baseline,
        observed=x.observed,
        path=batch["path"].reshape(n, 20, 3),
        tilt=batch["tilt"].reshape(n, 20),
        contact=batch["touch"].reshape(n, 20),
    )


def build(root, split, folder, model, *, verify=False, progress=None):
    root = Path(root)
    output = Path(folder) / split
    spec, parts, raw = catalog(root, split)

    def publish(path, data):
        if verify:
            if path.read_bytes() != data:
                raise ValueError(f"changed preview in {path.name}")
        else:
            seal(path, data)

    recipe = dict(
        format="track-samples-1",
        source=raw,
        model=model.identity,
        split=split,
        groups=spec["groups"],
        plans=spec["plans"],
        layout="group-branch-plan",
    )
    publish(output / "recipe.json", canonical(recipe) + b"\n")
    items = []
    for i, part in enumerate(parts):
        batch = read(root / split, part, split)
        arrays = project(model, batch)
        buf = io.BytesIO()
        np.savez_compressed(buf, **arrays)
        name = f"part-{i:05d}.npz"
        payload = buf.getvalue()
        publish(output / name, payload)
        items.append(dict(name=name, groups=part["count"], digest=digest(payload)))
        if progress:
            progress(part["first"] + part["count"], spec["groups"])
    blob = canonical(dict(recipe=recipe, parts=items)) + b"\n"
    publish(output / "manifest.json", blob)
    return digest(blob)


def load(folder, split):
    root = Path(folder) / split
    blob = (root / "manifest.json").read_bytes()
    index = parse(blob)
    recipe = index["recipe"]
    if (
        (root / "recipe.json").read_bytes() != canonical(recipe) + b"\n"
        or recipe["format"] != "track-samples-1"
        or recipe["split"] != split
        or recipe["layout"] != "group-branch-plan"
        or recipe["plans"] not in (1, 7)
        or sum(v["groups"] for v in index["parts"]) != recipe["groups"]
    ):
        raise ValueError("projection manifest")
    n = recipe["groups"] * recipe["plans"] * 3
    keys = {"sensors", "dynamics", "observed", "baseline", "path", "tilt", "contact"}
    table = {}
    start = 0
    for i, part in enumerate(index["parts"]):
        if part["name"] != f"part-{i:05d}.npz":
            raise ValueError("projection part order")
        raw = (root / part["name"]).read_bytes()
        if digest(raw) != part["digest"]:
            raise ValueError("projection archive")
        k = part["groups"] * recipe["plans"] * 3
        with np.load(io.BytesIO(raw), allow_pickle=False) as data:
            if sorted(data.files) != sorted(keys):
                raise ValueError("projection fields")
            for field in sorted(keys):
                a = data[field]
                if i == 0:
                    table[field] = np.empty((n, *a.shape[1:]), dtype=a.dtype)
                dst = table[field][start : start + k]
                if (
                    dst.shape != a.shape
                    or dst.dtype != a.dtype
                    or not np.isfinite(a).all()
                ):
                    raise ValueError("projection section shape")
                dst[:] = a
        start += k
    driving = Driving(*(table[f.name] for f in fields(Driving)))
    driving.validate()
    path, tilt, contact = (table[k] for k in ("path", "tilt", "contact"))
    if (
        path.shape != (n, 20, 3)
        or tilt.shape != (n, 20)
        or contact.shape != (n, 20)
        or not np.isin(contact, (0, 1)).all()
    ):
        raise ValueError("forecast labels")
    return Cases(
        driving,
        path,
        tilt,
        contact,
        recipe["groups"],
        recipe["plans"],
        split,
        digest(blob),
        recipe["model"],
    )


def main():
    from .fork import SPLITS

    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("corpus", type=Path)
    p.add_argument("motion_model", type=Path)
    p.add_argument("output", type=Path)
    p.add_argument("splits", nargs="+", choices=sorted(SPLITS))
    p.add_argument("--verify", action="store_true")
    a = p.parse_args()
    model = Model.load(a.motion_model)
    start = time.monotonic()
    for name in a.splits:

        def progress(at, total):
            if at % 256 == 0 or at == total:
                print(
                    f"{name} {at}/{total} after {time.monotonic() - start:.1f}s",
                    flush=True,
                )

        print(
            build(a.corpus, name, a.output, model, verify=a.verify, progress=progress)
        )


if __name__ == "__main__":
    main()
