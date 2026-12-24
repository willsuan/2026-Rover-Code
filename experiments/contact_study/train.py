"""Fit independent risk models, selecting by dev error before calibration."""

from __future__ import annotations
import argparse
import io
from pathlib import Path
from time import perf_counter

import numpy as np
from rover_replay.records import canonical, digest, natural, seal

from . import classical, dataset, predict

SEEDS = {name: 60953 for name in ("blind", "temporal", "paired")}
SEEDS.update(paired_b=61027, paired_c=61151)
BATCH = 64
EPOCHS = 36
STEP = 0.003


def splits(root):
    samples = {}
    hashes = {}
    identity = None
    for part in ("fit", "dev"):
        info, _, expected = dataset.inventory(root, part)
        tag = digest(canonical(dataset.identity(info)))
        if identity is not None and identity != tag:
            raise ValueError("different training and development contexts")
        identity = tag
        samples[part], got = dataset.read(root, part, expected=info)
        if got != expected or got in hashes.values():
            raise ValueError("training and development split integrity")
        hashes[part] = got
    return samples, hashes, identity


def verify_export(name, weights, dev, selected, reference):
    predict.check_shapes(name, weights)
    summary = dev.scores.reshape(-1, predict.FEATURE_DIM)
    if name == "ridge":
        p = predict.logistic(summary, weights)
    else:
        x = dev.timeline.reshape(-1, 20, 2, predict.FEATURES)
        r = np.concatenate(
            [
                predict.contact_rates(x[i : i + 512], weights, blind=name == "blind")
                for i in range(0, len(x), 512)
            ]
        )
        if not np.allclose(r, reference, rtol=3e-5, atol=2e-5):
            raise ValueError("per-interval hazard replay mismatch")
        p = predict.event_probability(r)
    brier = float(((p - dev.contact.ravel()) ** 2).mean())
    if not np.isfinite(brier) or abs(brier - selected["brier"]) > 5e-6:
        raise ValueError("contact prediction error on export")


def train(
    cache,
    out,
    names,
    *,
    threads=1,
    epochs=EPOCHS,
    device="cpu",
    verify=False,
    progress=None,
):
    natural(threads, 1, 32)
    natural(epochs, 1, 200)
    if (
        device not in ("cpu", "cuda")
        or not names
        or len(set(names)) != len(names)
        or any(k not in predict.MEMBERS for k in names)
    ):
        raise ValueError("training request")
    if any(k in predict.NEURAL for k in names):
        import torch
        from . import network

        torch.set_num_threads(threads)
        torch.use_deterministic_algorithms(device == "cpu")
    samples, hashes, identity = splits(cache)
    fit, dev = samples["fit"], samples["dev"]
    result = {}
    for name in names:

        def show(row):
            if progress and (
                row["epoch"] == 1 or row["epoch"] % 4 == 0 or row["epoch"] == epochs
            ):
                progress(
                    f"{name} {row['epoch']}/{epochs} brier {row['brier']:.7f} in {perf_counter() - started:.2f}s"
                )

        started = perf_counter()
        folder = Path(out) / name
        recipe = dict(numpy=np.__version__)
        sources = [Path(__file__), Path(predict.__file__)]
        if name == "ridge":
            sources.append(Path(classical.__file__))
            weights, curve = classical.fit(fit, dev)
            reference = None
        else:
            sources.append(Path(network.__file__))
            spec = dict(
                seed=SEEDS[name], device=device, batch=BATCH, epochs=epochs, step=STEP
            )
            recipe.update(**spec, torch=str(torch.__version__), threads=threads)
            weights, curve, reference = network.fit(
                fit, dev, name, progress=show, **spec
            )
        row = min(curve, key=lambda x: x["brier"])
        verify_export(name, weights, dev, row, reference)
        buffer = io.BytesIO()
        np.savez(buffer, **weights)
        data = buffer.getvalue()
        history = b"".join(canonical(r) + b"\n" for r in curve)
        metadata = dict(
            format="contact-net-1",
            scope="synthetic",
            name=name,
            context=identity,
            training=hashes,
            recipe=recipe,
            selected=row,
            weights=digest(data),
            curve=digest(history),
            source={src.name: digest(src.read_bytes()) for src in sources},
        )
        desc = canonical(metadata) + b"\n"
        for filename, value in [
            ("curve.jsonl", history),
            ("weights.npz", data),
            ("model.json", desc),
        ]:
            path = folder / filename
            if verify:
                if path.read_bytes() != value:
                    raise ValueError(
                        "contact training changed " + name + "/" + filename
                    )
            else:
                seal(path, value)
        export = predict.Model.load(
            folder, name, context=identity, manifest=digest(desc)
        )
        result[name] = export.identity
        if progress:
            progress(f"{name} {export.identity} selected {row}")
    return result


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("cache", type=Path)
    p.add_argument("out", type=Path)
    p.add_argument("names", nargs="+", choices=predict.MEMBERS)
    p.add_argument("--device", choices=("cpu", "cuda"), default="cpu")
    p.add_argument("--epochs", type=int, default=EPOCHS)
    p.add_argument("--threads", type=int, default=1)
    p.add_argument("--verify", action="store_true")
    a = p.parse_args()
    train(
        a.cache,
        a.out,
        a.names,
        epochs=a.epochs,
        threads=a.threads,
        device=a.device,
        verify=a.verify,
        progress=lambda s: print(s, flush=True),
    )


if __name__ == "__main__":
    main()
