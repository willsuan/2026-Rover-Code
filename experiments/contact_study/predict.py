"""Small first-contact models for offline CPU scoring. No fitting dependencies."""

from __future__ import annotations

from dataclasses import dataclass
import io
from pathlib import Path
import re
import zipfile

import numpy as np

from rover_dynamics.predict import affine
from rover_replay.records import canonical, digest, parse
from .evidence import FEATURES, SUMMARY, Inputs

HIDDEN = 24
WINDOW = 2
NEURAL = ("blind", "temporal", "paired", "paired_b", "paired_c")
MEMBERS = ("ridge", *NEURAL)
METHODS = ("link", "ridge", "blind", "temporal", "paired", "ensemble")
FEATURE_DIM = len(SUMMARY)
PARAMS = {
    "patch.weight": (HIDDEN, FEATURES),
    "patch.bias": (HIDDEN,),
    "context.weight": (HIDDEN, (2 * WINDOW + 2) * HIDDEN),
    "context.bias": (HIDDEN,),
    "refine.weight": (HIDDEN, HIDDEN),
    "refine.bias": (HIDDEN,),
    "out.weight": (1, HIDDEN),
    "out.bias": (1,),
}
LINEAR = {
    "mean": (FEATURE_DIM,),
    "scale": (FEATURE_DIM,),
    "coefficient": (FEATURE_DIM + 1,),
}


def silu(x):
    return x * (0.5 + 0.5 * np.tanh(0.5 * x))


def check_shapes(name, weights):
    if name not in MEMBERS:
        raise ValueError("contact model type")
    ridge = name == "ridge"
    layout = LINEAR if ridge else PARAMS
    if sorted(weights) != sorted(layout) or any(
        value.dtype != np.dtype(np.float64 if ridge else np.float32)
        or value.shape != layout[key]
        or not np.isfinite(value).all()
        or np.max(abs(value)) > 100.0
        for key, value in weights.items()
    ):
        raise ValueError("contact model parameters")
    if ridge and np.min(weights["scale"]) < 1e-3:
        raise ValueError("contact scaling")


def link(scores):
    """Height in clipped decimetres maps monotonically to [0,1]."""
    return np.clip(0.5 * scores[..., 0], 0.0, 1.0)


def logistic(scores, weights):
    z = (scores - weights["mean"]) / weights["scale"]
    w = weights["coefficient"]
    f = z @ w[1:] + w[0]
    return np.exp(-np.logaddexp(0.0, -f))


def contact_rates(timeline, weights, *, blind=False):
    """Nonnegative log-survival increments for each 100 ms bin, in both sides."""
    if (
        timeline.ndim != 4
        or timeline.shape[1:] != (20, 2, FEATURES)
        or timeline.dtype != np.float32
        or not np.isfinite(timeline).all()
        or not 1 <= len(timeline) <= 4096
        or np.max(abs(timeline)) > 10.0
    ):
        raise ValueError("suspension time series")
    x = timeline
    if blind:
        x = x.copy()
        x[..., :-8] = 0

    def layer(z, tag):
        return affine(z, weights[tag + ".weight"], weights[tag + ".bias"])

    a = silu(layer(x, "patch"))
    padded = np.zeros((len(a), 20 + 2 * WINDOW, 2, HIDDEN), dtype=np.float32)
    padded[:, WINDOW : WINDOW + 20] = a
    # The complete candidate command and current image are known together.
    # No measured future state participates in this temporal window.
    local = [padded[:, i : i + 20] for i in range(2 * WINDOW + 1)]
    local.append(a[:, :, ::-1, :])
    y = silu(layer(np.concatenate(local, axis=-1), "context"))
    y = y + silu(layer(y, "refine"))
    logits = layer(y, "out")[..., 0]
    return np.logaddexp(0.0, logits.astype(np.float64)).sum(-1)


def event_probability(rates):
    if (
        rates.ndim != 2
        or rates.shape[1] != 20
        or np.any(rates < 0)
        or not np.isfinite(rates).all()
    ):
        raise ValueError("survival increments")
    return -np.expm1(-rates.sum(axis=1, dtype=np.float64))


def check_fingerprint(s):
    if not isinstance(s, str) or not re.fullmatch("[0-9a-f]{64}", s):
        raise ValueError("model context digest")
    return s


@dataclass(frozen=True)
class Model:
    name: str
    weights: dict[str, np.ndarray]
    identity: str
    context: str

    def __post_init__(self):
        check_shapes(self.name, self.weights)
        check_fingerprint(self.identity)
        check_fingerprint(self.context)
        for p in self.weights.values():
            p.flags.writeable = False

    def values(self, scores, timeline):
        if (
            scores.shape != (len(timeline), FEATURE_DIM)
            or not np.isfinite(scores).all()
            or scores.dtype != np.float32
            or np.max(abs(scores)) > 10.0
        ):
            raise ValueError("suspension summaries")
        if self.name == "ridge":
            return logistic(scores, self.weights)
        rates = contact_rates(timeline, self.weights, blind=self.name == "blind")
        return event_probability(rates)

    def predict(self, x: Inputs):
        x.validate()
        return self.values(x.scores, x.timeline)

    @classmethod
    def load(cls, folder, name, *, context, manifest=None):
        folder = Path(folder)
        desc = (folder / "model.json").read_bytes()
        if len(desc) > 65536:
            raise ValueError("contact manifest size")
        info = parse(desc)
        if (
            info["format"] != "contact-net-1"
            or info["scope"] != "synthetic"
            or info["name"] != name
            or name not in MEMBERS
            or info["context"] != context
            or sorted(info["training"]) != ["dev", "fit"]
            or check_fingerprint(info["training"]["dev"])
            == check_fingerprint(info["training"]["fit"])
            or not canonical(info) + b"\n" == desc
            or (manifest is not None and digest(desc) != manifest)
        ):
            raise ValueError("incompatible contact model")
        path = folder / "weights.npz"
        if path.stat().st_size > 256 * 1024:
            raise ValueError("parameter archive size")
        raw = path.read_bytes()
        if digest(raw) != info["weights"]:
            raise ValueError("contact weight digest")
        layout = LINEAR if name == "ridge" else PARAMS
        with zipfile.ZipFile(io.BytesIO(raw)) as z:
            if sorted(z.namelist()) != sorted(k + ".npy" for k in layout) or any(
                i.file_size > 65536 for i in z.infolist()
            ):
                raise ValueError("parameter archive members")
        with np.load(io.BytesIO(raw), allow_pickle=False) as z:
            weights = dict(z)
        return cls(name, weights, digest(desc), context)


def score_models(models, summaries, timeline, *, block=512):
    """Score cached or fresh observations without any label-bearing object."""
    if (
        timeline.ndim < 4
        or timeline.shape[-3:] != (20, 2, FEATURES)
        or summaries.shape != (*timeline.shape[:-3], FEATURE_DIM)
        or not len(timeline)
        or not 1 <= block <= 4096
        or sorted(models) != sorted(MEMBERS)
        or len({m.context for m in models.values()}) != 1
    ):
        raise ValueError("contact panel inputs")
    t = timeline.reshape(-1, 20, 2, FEATURES)
    x = summaries.reshape(len(t), FEATURE_DIM)
    results = {"link": link(summaries).astype(np.float64)}
    for name, model in models.items():
        if name != model.name:
            raise ValueError("wrong model key")
        values = [
            model.values(x[start : start + block], t[start : start + block])
            for start in range(0, len(t), block)
        ]
        results[name] = np.concatenate(values).reshape(timeline.shape[:-3])
    results["ensemble"] = np.mean(
        [results[n] for n in ("paired", "paired_b", "paired_c")], axis=0
    )
    return {k: results[k] for k in METHODS}
