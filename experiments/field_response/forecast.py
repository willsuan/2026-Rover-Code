"""Freeze DRIVE paths before computing evaluation errors. Pure NumPy inference."""

from __future__ import annotations

import argparse
from dataclasses import dataclass, replace
from pathlib import Path
from time import perf_counter

import numpy as np
from rover_replay.records import digest, parse, seal
from response_study import predict as gru
from rover_dynamics import predict as affine
from . import base as B, chassis as C, data as D, kernel as K, reader as R

METHODS = ("ideal", "identified", "kernel", *R.KINDS)
INDIVIDUAL = tuple(f"{k}-{seed}" for k in R.KINDS for seed in R.SEEDS)


def names(split):
    if split not in ("dev", "same", "shift"):
        raise ValueError("invalid forecast partition")
    adapted = (
        []
        if split != "shift"
        else [f"{k}+{count}" for count in D.SHOTS[1:] for k in METHODS]
    )
    return [*METHODS, *INDIVIDUAL, *adapted]


def load(base, readers, vehicle, *, pilot=False):
    model, cfg, source = B.load(base, vehicle)
    hashes = {"identified": source}
    code = B.identity(B, affine, gru)
    code["__main__"] = digest(Path(__file__).with_name("train.py").read_bytes())
    networks = {}
    for k in R.KINDS:
        networks[k] = []
        for seed in R.SEEDS:
            obj, key = R.load(readers, model, k, seed, source, pilot)
            raw = R.path(readers, vehicle, k, seed).read_bytes()
            info = parse(raw)
            h = info["history"]
            if (
                digest(raw) != key
                or info["code"] != code
                or len(h) != (4 if pilot else 96)
                or len(h) != info["config"]["epochs"]
                or info["epoch"] != 1 + int(np.argmin([e["development"] for e in h]))
            ):
                raise ValueError("reader recipe or epoch changed")
            hashes[f"{k}-{seed}"] = key
            networks[k].append(obj)
    return model, cfg, networks, hashes


@dataclass(frozen=True)
class Source:
    model: C.Identified
    kernel: K.Kernel
    networks: dict

    @classmethod
    def build(cls, train, model, cfg, networks):
        if train.split != "fit":
            raise ValueError("source data must be from fit")
        return cls(model, K.fit(train, model.predict(train.request), cfg), networks)

    def one(self, k, q):
        if k == "ideal":
            return C.ideal(q)
        if k == "identified":
            return self.model.predict(q)
        if k == "kernel":
            return self.kernel.apply(q, self.model.predict(q))
        if k in R.KINDS:
            return R.mean(self.networks[k], q)
        raise ValueError("unknown predictor")

    def predict(self, q):
        result = {k: self.one(k, q) for k in METHODS[:3]}
        for k in R.KINDS:
            velocities = []
            for seed, net in zip(R.SEEDS, self.networks[k], strict=True):
                v = net.velocity(q)
                result[f"{k}-{seed}"] = C.integrate(v.astype(float))
                velocities.append(v)
            result[k] = C.integrate(np.mean(velocities, axis=0, dtype=float))
        return result


def mask(q, k):
    return q.blind() if k == "blind" else q


@dataclass(frozen=True)
class Correction:
    method: str
    count: int
    kernel: K.Kernel

    def apply(self, q, prediction):
        return self.kernel.apply(mask(q, self.method), prediction)


def corrections(source, support):
    """Each fit sees only the supervised support prefix of the indicated size."""
    layers = {}
    for count in D.SHOTS[1:]:
        panel = support.cut(count)
        for k in METHODS:
            q = mask(panel.request, k)
            observed = replace(panel, request=q)
            base = source.one(k, q)
            layer = K.fit(observed, base, K.ADAPT)
            layers[f"{k}+{count}"] = Correction(k, count, layer)
    return layers


def predict(source, layers, request):
    outputs = source.predict(request)
    for key, layer in layers.items():
        outputs[key] = layer.apply(request, outputs[layer.method])
    return outputs


def causal(source, layers, q):
    """Exercise the loaded predictors, including their support regressors."""
    q = q.take(slice(0, 9))
    ref = predict(source, layers, q)
    checked = 0
    for i in (1, 11, 19, 39):
        altered = q.plan.copy()
        altered[:, i:] = np.array([-2.0, 3.0])
        candidate = predict(source, layers, replace(q, plan=altered))
        for name, path in candidate.items():
            if not np.array_equal(ref[name][:, :i], path[:, :i]):
                raise ValueError(f"future input changed earlier output {name} at {i}")
            checked += 1
    empty = predict(source, layers, q.blind())
    for name in ref:
        if name.startswith("blind") and not np.array_equal(ref[name], empty[name]):
            raise ValueError(f"initial telemetry affected {name}")
    return checked


def metadata(vehicle, split, hashes):
    log, groups = D.schedule(vehicle, split)
    return dict(
        format="drive-prediction-1",
        recipe=digest(Path(__file__).read_bytes()),
        vehicle=vehicle,
        readers=hashes,
        split=split,
        table=log.sha,
        groups=groups.tolist(),
        methods=names(split),
        dtype="<f8",
        shape=[len(names(split)), len(groups) * D.ROWS, D.STEPS, 3],
    )


def store(root, doc, outputs, verify):
    keys = doc["methods"]
    if set(outputs) != set(keys):
        raise ValueError("wrong prediction set")
    for k in keys:
        D.check_array(outputs[k], tuple(doc["shape"][1:]))
    payload = np.stack([outputs[k] for k in keys]).astype("<f8", copy=False).tobytes()
    p = Path(root) / doc["vehicle"] / doc["split"]
    if verify:
        if p.with_suffix(".bin").read_bytes() != payload:
            raise ValueError("forecast replay differs")
    else:
        seal(p.with_suffix(".bin"), payload)
    return B.save(p.with_suffix(".json"), dict(**doc, sha256=digest(payload)), verify)


def main():
    p = argparse.ArgumentParser(description=__doc__)
    for name in ("data", "base", "readers", "out"):
        p.add_argument(name, type=Path)
    p.add_argument("--pilot", action="store_true")
    p.add_argument("--verify", action="store_true")
    args = p.parse_args()
    for vehicle in D.ROBOTS:
        model, cfg, networks, hashes = load(
            args.base, args.readers, vehicle, pilot=args.pilot
        )
        source = Source.build(D.load(args.data, vehicle, "fit"), model, cfg, networks)
        for split in ("dev",) if args.pilot else ("same", "shift"):
            start = perf_counter()
            layers = (
                corrections(source, D.load(args.data, vehicle, "support"))
                if split == "shift"
                else {}
            )
            q = D.load(args.data, vehicle, split).request
            checked = causal(source, layers, q)
            doc = metadata(vehicle, split, hashes)
            key = store(args.out, doc, predict(source, layers, q), args.verify)
            print(
                vehicle,
                split,
                len(q.plan),
                checked,
                key,
                round(perf_counter() - start, 3),
                flush=True,
            )


if __name__ == "__main__":
    main()
