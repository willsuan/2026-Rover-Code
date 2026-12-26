"""Train and independently reproduce the scales and correlation of frame errors."""

from __future__ import annotations
import argparse
import copy
import io
from pathlib import Path
import time

import numpy as np
import torch
from rover_replay.records import canonical, digest, parse
from .. import corpus
from . import joint, learn, views

SEED = 546817
EPOCHS = 16
PARENT = "bccdb8421ec6fae3d9e674268678c70e5cf7a9a56b8b2b5ac2e9fe1ef50425e9"
SELECTION = "e69d8861a6a14b5386774030ed00bbf297d5d03d1c9abd0e8f730cca2dbcd3c1"


def setup():
    learn.setup()
    torch.manual_seed(SEED)


def code():
    return {
        name: digest(Path(__file__).with_name(name).read_bytes())
        for name in ("joint.py", "joint_train.py")
    }


def encode(model):
    return corpus.encode(
        {k: t.detach().cpu().numpy() for k, t in model.state_dict().items()}
    )


def decode(base, blob):
    model = joint.Joint(base)
    reference = model.state_dict()
    with np.load(io.BytesIO(blob), allow_pickle=False) as data:
        if sorted(data.files) != sorted(reference):
            raise ValueError("joint tensor names")
        out = {}
        for name, ref in reference.items():
            x = data[name]
            if (
                x.dtype != np.float32
                or x.shape != ref.shape
                or not np.isfinite(x).all()
            ):
                raise ValueError("joint tensor shape or type")
            out[name] = torch.from_numpy(x)
            if name.startswith("basis.") and not torch.allclose(
                out[name], ref, atol=1e-5, rtol=1e-5
            ):
                raise ValueError("inconsistent Gaussian")
    if (out["scales.divisor"] <= 0).any():
        raise ValueError("invalid feature scale")
    for name in ("coherent", "scaled"):
        m = out[name]
        if (m.diagonal() <= 0).any() or m.triu(diagonal=1).any():
            raise ValueError("invalid spatial covariance factor")
    model.load_state_dict(out, strict=True)
    return model.eval()


@torch.no_grad()
def loss(model, data):
    total = 0.0
    for sl in learn.schedule(len(data)):
        x = data.features[sl]
        total += float(model.scales.loss(x, data.relative_energy[sl])) * len(x)
    return total / len(data)


def fit(model, training, dev, epochs, report=None):
    if type(epochs) is not int or not 1 <= epochs <= EPOCHS:
        raise ValueError("incorrect number of epochs")
    scale = model.scales
    # Chunked first and second moments avoid a second full feature matrix.
    total = torch.zeros(80, dtype=torch.float64)
    square = total.clone()
    for sl in learn.schedule(len(training)):
        x = training.features[sl].flatten(0, 2)
        total += x.sum(0, dtype=torch.float64)
        square += x.square().sum(0, dtype=torch.float64)
    n = len(training) * 7 * 40
    mean = total / n
    scale.offset.copy_(mean)
    scale.divisor.copy_((square / n - mean.square()).clamp(min=1e-5).sqrt())
    optimizer = torch.optim.AdamW(
        scale.parameters(), lr=0.003, weight_decay=0.006, foreach=False
    )
    step = torch.optim.lr_scheduler.CosineAnnealingLR(
        optimizer, epochs, eta_min=0.00025
    )
    history = []
    best = None
    chosen = None
    for j in range(epochs):
        scale.train()
        order = torch.randperm(len(training))
        value = 0.0
        for sl in learn.schedule(len(training)):
            idx = order[sl]
            optimizer.zero_grad(set_to_none=True)
            score = scale.loss(training.features[idx], training.relative_energy[idx])
            score.backward()
            torch.nn.utils.clip_grad_norm_(
                scale.parameters(), 1.0, error_if_nonfinite=True
            )
            optimizer.step()
            value += len(idx) * float(score.detach())
        step.step()
        scale.eval()
        entry = dict(
            epoch=j + 1, train=value / len(training), development=loss(model, dev)
        )
        history.append(entry)
        if not np.isfinite([entry["train"], entry["development"]]).all():
            raise ValueError("invalid optimization")
        if best is None or entry["development"] < best["development"]:
            best = entry
            chosen = copy.deepcopy(scale.state_dict())
        if report:
            report(entry)
    scale.load_state_dict(chosen)
    model.calibrate(training)
    return best["epoch"], history


def build(
    root,
    parent,
    out,
    expected,
    epochs=EPOCHS,
    *,
    pilot=False,
    verify=False,
    report=None,
):
    setup()
    if not pilot and (expected != PARENT or epochs != EPOCHS):
        raise ValueError("full fit requires the registered parent and epoch count")
    t = time.perf_counter()
    base, info = learn.read(parent, expected, full=not pilot)
    model = joint.Joint(base)
    tables = {}
    for part, key in (("fit", "fit"), ("dev", "development")):
        data = views.load(root, part, controls=False)
        if data.hashes != info[key]:
            raise ValueError("different parent data")
        tables[part] = joint.training_matrix(base, model, data)
        del data
    prep = time.perf_counter() - t
    t = time.perf_counter()
    saved, history = fit(model, tables["fit"], tables["dev"], epochs, report)
    elapsed = time.perf_counter() - t
    raw = encode(model)
    identity = canonical(
        dict(
            format="joint-camera-error-1",
            pilot=pilot,
            code=code(),
            model=expected,
            epochs=epochs,
            chosen=saved,
            history=history,
            weights=digest(raw),
            parameters=sum(p.numel() for p in model.parameters()),
            versions=dict(numpy=np.__version__, torch=str(torch.__version__)),
            seed=SEED,
        )
    )
    out.mkdir(exist_ok=True, parents=True)
    corpus.write_once(out / "joint.npz", raw, verify)
    corpus.write_once(out / "fit.json", identity, verify)
    return digest(identity), dict(prepare=prep, optimize=elapsed)


def read(parent, folder, expected, *, pilot=False):
    h = (folder / "fit.json").read_bytes()
    desc = parse(h)
    if (
        digest(h) != expected
        or canonical(desc) != h
        or desc["format"] != "joint-camera-error-1"
        or desc["pilot"] is not pilot
        or desc["code"] != code()
        or desc["seed"] != SEED
        or (not pilot and (desc["model"] != PARENT or desc["epochs"] != EPOCHS))
        or len(desc["history"]) != desc["epochs"]
        or desc["chosen"]
        != min(desc["history"], key=lambda r: r["development"])["epoch"]
    ):
        raise ValueError("unrecognized joint fit")
    payload = (folder / "joint.npz").read_bytes()
    if digest(payload) != desc["weights"]:
        raise ValueError("modified covariance")
    base, parent_info = learn.read(parent, desc["model"], full=not pilot)
    return base, decode(base, payload), parent_info


def main():
    p = argparse.ArgumentParser(description=__doc__)
    for name in ("root", "parent", "out"):
        p.add_argument(name, type=Path)
    p.add_argument("--model", default=PARENT)
    p.add_argument("--epochs", type=int, default=EPOCHS)
    p.add_argument("--pilot", action="store_true")
    p.add_argument("--verify", action="store_true")
    p.add_argument("--timing", type=Path)
    a = p.parse_args()
    key, cost = build(
        a.root,
        a.parent,
        a.out,
        a.model,
        a.epochs,
        pilot=a.pilot,
        verify=a.verify,
        report=lambda x: print(x, flush=True),
    )
    if a.timing:
        corpus.write_once(a.timing, canonical(dict(sha256=key, seconds=cost)), False)
    print(key, cost, flush=True)


if __name__ == "__main__":
    main()
