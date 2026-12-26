"""Fit a recurrent quantile scale, then calibrate whole trajectories separately."""

from __future__ import annotations

import argparse
import math
from pathlib import Path

import numpy as np

from keyframe_motion import cohort
from rover_replay.records import canonical, digest, parse
from . import capture, dataset, radius as R, select

SEED = 742311
BATCH = 128
EPOCHS = 40


def examples(model, data):
    pose, gates = model.evaluate(data.sensor)
    raw = data.sensor
    if not model.recipe.fine:
        raw = raw | {k: np.zeros_like(raw[k]) for k in capture.EXTRA}
    x = R.sequence(raw, pose, gates)
    y = R.norm(pose[..., :2] - data.truth[..., :2])
    if y.shape != (len(x), R.STEPS) or not np.isfinite(y).all():
        raise ValueError("invalid radius labels")
    return x, y


def fit(training, development, pilot, progress=None):
    import torch
    from torch import nn

    torch.use_deterministic_algorithms(True)
    torch.set_num_threads(1)
    torch.manual_seed(SEED)
    rng = np.random.default_rng(SEED)
    hidden = R.HIDDEN
    x, y = training
    weights = {
        "center": x.mean((0, 1)),
        "scale": x.std((0, 1)).clip(1e-4),
        "elapsed": np.quantile(y, R.QUANTILE, axis=0).clip(1e-5),
    }

    class Network(nn.Module):
        def __init__(self):
            super().__init__()
            self.first = nn.Linear(len(R.FIELDS), hidden)
            self.cell = nn.GRU(hidden, hidden, batch_first=True)
            self.final = nn.Linear(hidden, 1)
            nn.init.constant_(self.final.bias, -4.0)

        def forward(self, x):
            u = self.first(x).tanh()
            h, _ = self.cell(u)
            return self.final(h + u).squeeze(-1).clamp(-9.0, 2.0)

    def tensors(pair):
        a, b = pair
        return (
            torch.tensor(R.normalize(a, weights), dtype=torch.float32),
            torch.tensor(np.log(b.clip(1e-5)), dtype=torch.float32),
        )

    def pinball(prediction, label):
        z = label - prediction
        return torch.maximum(R.QUANTILE * z, (R.QUANTILE - 1.0) * z).mean()

    train_x, train_y = tensors(training)
    dev_x, dev_y = tensors(development)
    net = Network()
    epochs = 2 if pilot else EPOCHS
    opt = torch.optim.AdamW(net.parameters(), lr=0.003, weight_decay=0.001)
    schedule = torch.optim.lr_scheduler.CosineAnnealingLR(opt, epochs, eta_min=1e-4)
    history = []
    best = None
    for epoch in range(1, epochs + 1):
        net.train()
        order = rng.permutation(len(train_x))
        for i in range(0, len(order), BATCH):
            chosen = order[i : i + BATCH]
            opt.zero_grad(set_to_none=True)
            loss = pinball(net(train_x[chosen]), train_y[chosen])
            loss.backward()
            nn.utils.clip_grad_norm_(net.parameters(), 2.0, error_if_nonfinite=True)
            opt.step()
        schedule.step()
        net.eval()
        with torch.no_grad():
            prediction = torch.cat([net(a) for a in dev_x.split(BATCH)])
            score = pinball(prediction, dev_y).item()
        if not np.isfinite(score):
            raise ValueError("nonfinite radius objective")
        if not history or score < min(history):
            state = {
                k: v.detach().numpy().astype(float) for k, v in net.state_dict().items()
            }
            best = R.Scale(weights | state), prediction.numpy()
        history.append(score)
        if progress:
            progress(epoch, score)
    model, log_scale = best
    numerical = np.log(model.predict(development[0])["recurrent"])
    gap = float(abs(numerical - log_scale).max())
    if not np.isfinite(gap) or gap > 1e-4:
        raise ValueError("radius export disagrees with training")
    return model, dict(
        seed=SEED,
        batch=BATCH,
        torch=torch.__version__,
        epoch=int(np.argmin(history)) + 1,
        history=history,
        max_log_difference=gap,
    )


def calibrate(groups, error, scales):
    """Take a single simultaneous worst-view score per physical drive."""
    if (
        error.ndim != 2
        or error.shape[1] != R.STEPS
        or not np.isfinite(error).all()
        or error.min() < 0
        or set(scales) != set(R.METHODS)
        or not groups
    ):
        raise ValueError("invalid trajectory comparison")
    details = {}
    factors = {}
    for name, values in scales.items():
        if (
            values.shape != error.shape
            or not np.isfinite(values).all()
            or values.min() <= 0
        ):
            raise ValueError("invalid uncertainty scale")
        peak = (error / values).max(1)
        entries = {}
        for group, indices in groups.items():
            if (
                indices.ndim != 2
                or indices.dtype.kind not in "iu"
                or indices.size == 0
                or indices.min() < 0
                or indices.max() >= len(error)
                or len(np.unique(indices)) != indices.size
            ):
                raise ValueError("bad calibration pairing")
            n = len(indices)
            k = min(n, math.ceil(0.95 * (n + 1)))
            ratios = peak[indices].max(1)
            entries[group] = dict(
                n=n, rank=k, bound=float(np.partition(ratios, k - 1)[k - 1])
            )
        details[name] = entries
        factors[name] = max(e["bound"] for e in entries.values())
        if not np.isfinite(factors[name]) or not 0.0 < factors[name] <= 1e5:
            raise ValueError("unsupported uncertainty factor")
    return factors, details


def inputs(source):
    ids, seen = {}, set()
    for split in ("train", "dev"):
        data = source.open(split)
        if data.motions & seen:
            raise ValueError("reused scale training motion")
        ids.update(data.identities)
        seen.update(data.motions)
        del data
    return ids, seen


def report(source, selection, inputs, scale, info):
    driver = digest(Path(__file__).read_bytes())
    if (
        len(info["history"]) != (2 if source.pilot else EPOCHS)
        or info["seed"] != SEED
        or info["batch"] != BATCH
        or not np.isfinite(info["history"]).all()
        or info["epoch"] != int(np.argmin(info["history"])) + 1
        or not 0.0 <= info["max_log_difference"] <= 1e-4
    ):
        raise ValueError("changed scale history")
    return dict(
        format="precision-uncertainty-1",
        scope="synthetic",
        pilot=source.pilot,
        selection=selection,
        driver=driver,
        code=dataset.code(R),
        scale=digest(R.encode(scale)),
        inputs=inputs,
        fit=info,
    )


def calibration(source, model, score_key, seen, scale):
    data = source.open("cal")
    if data.motions & seen or set(data.groups) != set(dataset.MIXED):
        raise ValueError("unexpected calibration motions or groups")
    x, y = examples(model, data)
    factors, details = calibrate(data.groups, y, scale.predict(x))
    return dict(
        format="precision-calibration-1",
        scope="synthetic",
        pilot=source.pilot,
        inputs=data.identities,
        fit=score_key,
        factors=factors,
        groups=details,
    ), seen | data.motions


def run(source, models, out, verify=False, progress=None):
    name, readers, selection = select.read(source, models)
    train = source.open("train")
    a = examples(readers[name], train)
    seen = train.motions
    ids = train.identities.copy()
    del train
    dev = source.open("dev")
    if dev.motions & seen:
        raise ValueError("reused scale training motion")
    seen |= dev.motions
    ids.update(dev.identities)
    b = examples(readers[name], dev)
    del dev
    scale, info = fit(a, b, source.pilot, progress)
    del a, b
    doc = report(source, selection, ids, scale, info)
    cohort.save(out / "scale.json", R.encode(scale), verify)
    score = cohort.store(out / "fit.json", doc, verify)
    record, _ = calibration(source, readers[name], score, seen, scale)
    return cohort.store(out / "calibration.json", record, verify)


def read(source, models, out):
    name, readers, selection = select.read(source, models)
    ids, seen = inputs(source)
    doc = (out / "fit.json").read_bytes()
    obj = parse(doc)
    scale = R.decode((out / "scale.json").read_bytes(), obj["scale"])
    if doc != canonical(report(source, selection, ids, scale, obj["fit"])) + b"\n":
        raise ValueError("different radius fit")
    record, seen = calibration(source, readers[name], digest(doc), seen, scale)
    key = cohort.store(out / "calibration.json", record, True)
    return (name, readers, selection), (scale, record["factors"], key), seen


def main():
    p = argparse.ArgumentParser(description=__doc__)
    capture.arguments(p)
    p.add_argument("models", type=Path)
    p.add_argument("out", type=Path)
    args = p.parse_args()

    def progress(epoch, score):
        print(epoch, round(score, 7), flush=True)

    source = dataset.Source(capture.paths(args), args.pilot)
    print(run(source, args.models, args.out, args.verify, progress))


if __name__ == "__main__":
    main()
