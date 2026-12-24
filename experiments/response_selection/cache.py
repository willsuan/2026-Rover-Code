"""Evaluate frozen predictors on mechanical windows once before fitting selectors."""

from __future__ import annotations

import argparse
from dataclasses import dataclass
import io
from pathlib import Path
import numpy as np

from response_study import catalog, drives, encoding, evaluate
from rover_dynamics.observations import History, Query
from rover_replay.records import canonical, digest, parse, seal
from . import features, experts

SPLITS = {
    "train": (482293, 2048, 712661),
    "tune": (681523, 512, 712663),
    "confirm": (424541, 2048, 712667),
}
FAULTS = ("clean", "bias", "late")
PARTS = drives.PAIRED


def code():
    from response_study import predict, estimate, kernels
    from rover_dynamics import predict as prior, response, motion, observations

    files = (
        predict,
        estimate,
        kernels,
        encoding,
        prior,
        response,
        motion,
        observations,
        catalog,
        drives,
        features,
        experts,
    )
    return {m.__name__: digest(Path(m.__file__).read_bytes()) for m in files} | {
        "response_selection.cache": digest(Path(__file__).read_bytes())
    }


def observed(q, seed, fault):
    h = encoding.noisy(q.history, seed)
    if fault == "late":

        def late(x):
            return np.concatenate((x[:, :1], x[:, :-1]), axis=1)

        h = History(h.actions, late(h.encoder), late(h.gyro))
    elif fault == "bias":
        h = History(h.actions, h.encoder, h.gyro + np.float32(0.08))
    elif fault != "clean":
        raise ValueError("unknown observation error")
    out = Query(h, q.plan)
    out.validate()
    return out


@dataclass(frozen=True)
class Bundle:
    x: np.ndarray
    forecasts: np.ndarray
    initial: np.ndarray
    actual: np.ndarray
    requests: np.ndarray
    proposal: np.ndarray

    def validate(self, n):
        shapes = dict(
            x=(features.WIDTH,),
            forecasts=(4, 30, 3),
            initial=(2, 30, 3),
            actual=(30, 3),
            requests=(20, 2),
            proposal=(30, 2),
        )
        for key, shape in shapes.items():
            v = getattr(self, key)
            if (
                v.shape != (n, *shape)
                or not np.isfinite(v).all()
                or v.dtype
                != np.dtype("f8" if key in ("forecasts", "initial") else "f4")
            ):
                raise ValueError("selector input " + key)
        if (
            np.max(abs(self.requests)) > 0.95001
            or np.max(abs(self.proposal)) > 0.95001
            or self.proposal[:, -10:].any()
        ):
            raise ValueError("selector plans")


def extract(q, target, fitted):
    out = []
    for i in range(0, len(q.plan), 128):
        z = q.take(slice(i, i + 128))
        c = experts.condition(z.history, fitted)
        a = c.motions(z.plan, retain=True)
        out.append((c.observed, a.twist, a.original))
    bundle = Bundle(
        *(np.concatenate(y) for y in zip(*out)), target, q.history.actions, q.plan
    )
    bundle.validate(len(q.plan))
    return bundle


def cat(rows):
    return Bundle(
        *(np.concatenate([getattr(r, k) for r in rows]) for k in Bundle.__annotations__)
    )


@dataclass(frozen=True)
class Dataset:
    identity: str
    recipe: dict
    rows: dict

    def merged(self):
        return cat([self.rows[k] for k in PARTS])


def spec(split, fault, models):
    if split not in SPLITS or fault not in FAULTS:
        raise ValueError("split or perturbation")
    seed, n, errors = SPLITS[split]
    return dict(
        format="motion-selection-input-1",
        scope="synthetic",
        split=split,
        count=n,
        seed=seed,
        readings=errors,
        models=models,
        parts=list(PARTS),
        features=list(features.NAMES),
        experts=list(experts.NAMES),
        fault=fault,
        numpy=np.__version__,
        code=code(),
    )


def build(root, response, prior, out, split, *, fault="clean", verify=False):
    def publish(path, payload):
        if verify:
            if path.read_bytes() != payload:
                raise ValueError("different frozen expert data " + path.name)
        else:
            seal(path, payload)

    fitted = experts.load(prior, response)
    recipe = spec(split, fault, {k: m.identity for k, m in fitted.items()})
    entries = {}
    source = None
    folder = out / split / fault
    publish(folder / "recipe.json", canonical(recipe))
    for part in PARTS:
        info = parse((root / part / "recipe.json").read_bytes())
        if info["seed"] != recipe["seed"] or info["groups"] != recipe["count"]:
            raise ValueError("unexpected mechanical source")
        d = catalog.read(root, part)
        q = observed(d.query, recipe["readings"], fault)
        if source is None:
            source = q
        evaluate.check_pair(source, q)
        b = extract(q, d.target.path, fitted)
        buf = io.BytesIO()
        np.savez_compressed(buf, **vars(b))
        payload = buf.getvalue()
        publish(folder / (part + ".npz"), payload)
        entries[part] = dict(source=d.manifest, sha256=digest(payload))
    manifest = canonical(dict(recipe=recipe, entries=entries))
    publish(folder / "manifest.json", manifest)
    return digest(manifest)


def read(out, split, fault="clean"):
    if split not in SPLITS or fault not in FAULTS:
        raise ValueError("dataset name")
    folder = out / split / fault
    raw = (folder / "manifest.json").read_bytes()
    doc = parse(raw)
    recipe = doc["recipe"]
    models = recipe["models"]
    expected = spec(split, fault, models)
    if (
        set(models) != set(experts.NAMES)
        or any(type(v) is not str or len(v) != 64 for v in models.values())
        or raw != canonical(dict(recipe=expected, entries=doc["entries"]))
        or canonical(expected) != (folder / "recipe.json").read_bytes()
        or set(doc["entries"]) != set(PARTS)
    ):
        raise ValueError("changed selection dataset")
    data = {}
    for part in PARTS:
        blob = (folder / (part + ".npz")).read_bytes()
        if digest(blob) != doc["entries"][part]["sha256"]:
            raise ValueError("changed predictor outputs")
        with np.load(io.BytesIO(blob), allow_pickle=False) as f:
            b = Bundle(**dict(f))
        b.validate(recipe["count"])
        if data:
            ref = data[PARTS[0]]
            if not np.array_equal(b.requests, ref.requests) or not np.array_equal(
                b.proposal, ref.proposal
            ):
                raise ValueError("mismatched requests")
        data[part] = b
    return Dataset(digest(raw), recipe, data)


def main():
    p = argparse.ArgumentParser(description=__doc__)
    for k in ("root", "response", "prior", "out"):
        p.add_argument(k, type=Path)
    p.add_argument("split", choices=SPLITS)
    p.add_argument("faults", choices=FAULTS, nargs="+")
    p.add_argument("--verify", action="store_true")
    a = p.parse_args()
    for fault in a.faults:
        print(
            fault,
            build(
                a.root,
                a.response,
                a.prior,
                a.out,
                a.split,
                fault=fault,
                verify=a.verify,
            ),
            flush=True,
        )


if __name__ == "__main__":
    main()
