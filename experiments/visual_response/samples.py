"""Select a frozen camera observer. Never pass pose or privileged signals to it."""

from __future__ import annotations
from dataclasses import dataclass
from pathlib import Path
import argparse
import io

import cv2
import numpy as np

from response_study import catalog, drives
from rover_dynamics import observations as o, motion
from rover_replay.records import canonical, parse, digest, seal
from visual_motion import evidence as E, fusion as F, evaluate as D, online
from wheel_localization import signals as S, model as W

from . import record as R, window


@dataclass(frozen=True)
class Camera:
    method: str
    local: W.Model
    gate: F.Model | None
    selection: str

    @classmethod
    def load(cls, prior, models, selection, *, pilot=False):
        raw = Path(selection).read_bytes()
        doc = parse(raw)
        chosen = doc["chosen"]
        if (
            doc["format"] != "stereo-choice-1"
            or doc["scope"] != "synthetic-development"
            or doc["pilot"] is not pilot
            or doc["code"] != digest(Path(D.__file__).read_bytes())
            or canonical(doc) + b"\n" != raw
            or set(doc["objective_m"]) != set(F.METHODS)
            or chosen != min(F.METHODS, key=doc["objective_m"].get)
        ):
            raise ValueError("camera choice")
        suite = D.Suite.load(prior, models, doc["inputs"], pilot=pilot)
        if suite.keys != doc["models"] or online.local_identity() != suite.local.key:
            raise ValueError("camera model mismatch")
        return cls(chosen, suite.local, suite.models.get(chosen), digest(raw))

    def observe(self, past, gyro, images, quality):
        n = len(past)
        rates = S.Evidence("none", past, np.empty((n, R.END, 0), np.float32), gyro)

        def pad(x, shape):
            if x.shape != (n, R.END - R.START, *shape):
                raise ValueError("history images")
            return np.concatenate(
                [np.zeros((n, R.START, *shape), np.float32), x], axis=1
            )

        view = E.View(rates, pad(images, (4, 14)), pad(quality, (8,)))
        b = E.encode(view, self.local)
        forecast = self.gate(b) if self.gate else F.geometry(self.method, b, view)
        return (
            forecast.velocity[:, R.HISTORY :].astype("f4"),
            b.local[:, R.HISTORY :],
            b.valid[:, R.HISTORY :, 1:],
        )


def source_id():
    modules = (R, window, D, F, E, S, W)
    return {
        **{mod.__name__: digest(Path(mod.__file__).read_bytes()) for mod in modules},
        "samples": digest(Path(__file__).read_bytes()),
    }


def compress(records):
    return {k: np.stack([x[k] for x in records]) for k in records[0]}


def verify_row(key, row, x):
    camera, gaps = R.appearance(key, row["index"])
    if (
        row["drive"] != key.start + row["index"]
        or row["appearance"] != camera.condition
        or row["gaps"] != list(gaps)
    ):
        raise ValueError("mismatched camera draw")
    for tick in gaps:
        if x["images"][tick - R.START - 1 : tick - R.START + 1].any():
            raise ValueError("missing image reused")


def previous_check(reference, rows, x):
    ids = [r["drive"] for r in rows]
    h = reference.query.history
    for got, want in (
        (x["request"][:, 20:40], h.actions[ids]),
        (x["request"][:, 40:], reference.query.plan[ids]),
        (x["privileged"][..., :6], h.encoder[ids]),
        (x["privileged"][..., 6], h.gyro[ids]),
        (x["path"], reference.target.path[ids]),
    ):
        if not np.array_equal(got, want):
            raise ValueError("rolling response source changed")


def check(data, n):
    expected = dict(
        request=(50, 2),
        camera=(20, 2),
        blind=(20, 2),
        gyro=(20,),
        support=(20, 4),
        past=(20, 3),
        privileged=(20, 7),
        path=(30, 3),
    )
    if set(data) != set(expected):
        raise ValueError("different camera windows")
    for k, shape in expected.items():
        x = data[k]
        if (
            x.shape != (n, *shape)
            or x.dtype != np.dtype("?" if k == "support" else "f4")
            or not np.isfinite(x).all()
        ):
            raise ValueError("bad window array " + k)
    if (
        np.max(abs(data["request"])) > 0.95001
        or data["request"][:, -10:].any()
        or np.max(abs(data["path"])) > 12
        or np.max(abs(data["gyro"])) > 10
    ):
        raise ValueError("bad response bounds")
    for k in ("camera", "blind"):
        if np.max(abs(data[k])) > 12:
            raise ValueError("bad response measurement")


def reduce(root, out, name, camera, reference, *, pilot=False, verify=False):
    key = R.Index.make(name, pilot)
    repo = R.repository(root, name, pilot=pilot)
    rows = []
    records = []
    for row, x in repo.read():
        verify_row(key, row, x)
        rows.append(row)
        records.append(x)
    raw = compress(records)
    if name in (*R.TRAIN, "dev") and not pilot:
        if reference is None or reference.split != key.source:
            raise ValueError("missing reference archive")
        previous_check(reference, rows, raw)
    values = []
    for i in range(0, len(rows), 128):
        s = slice(i, i + 128)
        values.append(
            camera.observe(
                raw["request"][s, :40],
                raw["gyro"][s],
                raw["images"][s],
                raw["quality"][s],
            )
        )
    seen, blind, valid = (np.concatenate(x) for x in zip(*values, strict=True))
    data = dict(
        request=raw["request"][:, 20:],
        camera=seen,
        blind=blind,
        support=valid,
        gyro=raw["gyro"][:, 20:],
        past=raw["past"],
        privileged=raw["privileged"],
        path=raw["path"],
    )
    check(data, len(rows))
    buf = io.BytesIO()
    np.savez_compressed(buf, **data)
    payload = buf.getvalue()
    attrs = [
        {k: r[k] for k in ("drive", "appearance", "gaps", "errors", "settings")}
        for r in rows
    ]
    meta = (
        canonical(
            dict(
                format="camera-windows-1",
                identity=repo.inventory()[1],
                pilot=pilot,
                reference=None if reference is None else reference.manifest,
                part=name,
                selection=camera.selection,
                method=camera.method,
                inputs=digest(canonical(attrs)),
                sha=digest(payload),
                code=source_id(),
            )
        )
        + b"\n"
    )
    for suffix, blob in ((".npz", payload), (".json", meta)):
        path = out / (name + suffix)
        if verify:
            if path.read_bytes() != blob:
                raise ValueError("different measurements")
        else:
            seal(path, blob)
    return digest(meta)


@dataclass(frozen=True)
class Examples:
    data: dict
    keys: dict
    matches: dict
    selection: str
    method: str

    @property
    def plan(self):
        return self.data["request"][:, 20:]

    @property
    def path(self):
        return self.data["path"]

    def history(self, mode="camera"):
        a = self.data
        if mode in ("camera", "blind"):
            y = np.concatenate((a[mode], a["gyro"][..., None]), axis=-1)
        elif mode == "ideal":
            y = motion.body_increments(a["past"]).astype("f4")
        else:
            raise ValueError("history mode")
        return window.History(a["request"][:, :20], y)

    def with_encoders(self):
        a = self.data
        return o.Query(
            o.History(
                a["request"][:, :20], a["privileged"][..., :6], a["privileged"][..., 6]
            ),
            self.plan,
        )


def load(root, names, *, pilot=False):
    if not names or len(names) != len(set(names)):
        raise ValueError("split count")
    keys = {}
    matches = {}
    methods = set()
    examples = []
    code = source_id()
    for name in names:
        key = R.Index.make(name, pilot)
        raw = (root / (name + ".json")).read_bytes()
        meta = parse(raw)
        blob = (root / (name + ".npz")).read_bytes()
        if (
            meta["format"] != "camera-windows-1"
            or meta["pilot"] is not pilot
            or meta["part"] != name
            or meta["sha"] != digest(blob)
            or meta["code"] != code
            or meta["method"] not in F.METHODS
            or canonical(meta) + b"\n" != raw
        ):
            raise ValueError("different camera evidence")
        with np.load(io.BytesIO(blob), allow_pickle=False) as f:
            if len(set(f.files)) != len(f.files):
                raise ValueError("duplicate field")
            x = dict(f)
        check(x, key.count)
        keys[name] = digest(raw)
        methods.add((meta["selection"], meta["method"]))
        matches[name] = meta["inputs"]
        examples.append(x)
    if len(methods) != 1:
        raise ValueError("mixed camera observers")
    data = {k: np.concatenate([r[k] for r in examples]) for k in examples[0]}
    return Examples(data, keys, matches, *methods.pop())


def matched(groups):
    if set(groups) != set(R.HELD):
        raise ValueError("missing intervention")
    a = groups["reference"]
    for name, q in groups.items():
        if (
            q.selection != a.selection
            or q.method != a.method
            or q.matches[name] != a.matches["reference"]
            or not np.array_equal(q.data["request"], a.data["request"])
        ):
            raise ValueError("changed paired interventions")


def main():
    cv2.setNumThreads(1)
    parser = argparse.ArgumentParser(description=__doc__)
    for k in ("archive", "prior", "gates", "selection", "previous", "output"):
        parser.add_argument(k, type=Path)
    parser.add_argument("parts", choices=R.PARTS, nargs="+")
    parser.add_argument("--pilot", action="store_true")
    parser.add_argument("--verify", action="store_true")
    a = parser.parse_args()
    camera = Camera.load(a.prior, a.gates, a.selection, pilot=a.pilot)
    old = {}
    for part in a.parts:
        name = R.Index.make(part, a.pilot).source
        if name in ("fit", "dev") and not a.pilot and name not in old:
            if (
                parse((a.previous / name / "recipe.json").read_bytes())["seed"]
                != drives.SEED
            ):
                raise ValueError("wrong original response archive")
            old[name] = catalog.read(a.previous, name)
        print(
            part,
            reduce(
                a.archive,
                a.output,
                part,
                camera,
                old.get(name),
                pilot=a.pilot,
                verify=a.verify,
            ),
            flush=True,
        )


if __name__ == "__main__":
    main()
