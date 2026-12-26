"""Forecast with explicit sensor boundaries and a second independent strip veto.

No timeline with a reconstructed rate is exported as telemetry. An invalid
estimate can supply a diagnostic error but can never supply an admission.
"""

from __future__ import annotations
from dataclasses import dataclass
import numpy as np

from rover_dynamics.observations import RADIUS
from . import archive, photometry, response
from .. import portable, assessment
from ..efficient import inputs

VISION = ("population", "optical", "neural")
GYRO = ("no_wheels", "fixed", "mixture")
METHODS = (*VISION, *GYRO, "measured")
IMAGES = {"past", "video", "disparity", "plans"}


def recover(model, method, past, *, gyro=None, video=None):
    if (
        method not in (*VISION, "fixed", "mixture")
        or (gyro is not None) != (method in GYRO)
        or (video is not None) != (method in ("optical", "neural"))
    ):
        raise ValueError("supply just the registered recovery signals")
    prior = model.family.prior(past)
    if method in GYRO:
        return prior.condition(gyro, mixture=method == "mixture")
    if method == "population":
        return response.Estimate(prior.mean)
    image = photometry.evidence(video, prior.arc)
    if image is None:
        return response.Estimate(prior.mean, supported=False)
    return prior.visual(
        photometry.fixed(image)
        if method == "optical"
        else photometry.predict(image, model.members),
        supported=True,
    )


@dataclass(frozen=True)
class Trial:
    method: str
    review: portable.Review
    estimate: response.Estimate | None
    rigid: portable.Review | None

    def __post_init__(self):
        if (
            self.method not in METHODS
            or (self.estimate is None) != (self.method in ("no_wheels", "measured"))
            or (self.rigid is None) != (self.method == "measured")
        ):
            raise ValueError("incomplete review")

    @property
    def status(self):
        if self.estimate is None:
            return "reference"
        if not self.estimate.supported:
            return "unsupported_registration"
        if not self.estimate.plausible:
            return "outside_limits"
        return "estimated"

    @property
    def eligible(self):
        own = self.review.supported.copy()
        if self.rigid is not None:
            own &= self.rigid.supported
        if self.status not in ("reference", "estimated"):
            own[:] = False
        return own

    def gates(self, levels):
        masks = compose(
            self.method,
            self.review.forecast,
            self.review.strip[None],
            self.eligible[None],
            self.rigid.strip[None] if self.rigid is not None else None,
            levels,
        )
        return {k: v[0] for k, v in masks.items()}


def compose(name, prediction, strip, support, rigid, levels):
    """All thresholds are strict. The rigid path never depends on a rate."""
    if name not in METHODS or (rigid is None) != (name == "measured"):
        raise ValueError("unknown strip domain")
    base = levels[name]

    def mask(v, limit):
        if limit["percent"] != 1:
            raise ValueError("only the 1% study is registered")
        return assessment.admit(v, support, limit)

    own = mask(strip, base["geometry"])
    other = (
        mask(rigid, levels["no_wheels"]["geometry"]) if rigid is not None else support
    )
    risk = mask(prediction.probability, base["risk"])
    return dict(
        support=support, path=own, rigid=other, risk=risk, admitted=own & other & risk
    )


@dataclass(frozen=True)
class System:
    response: archive.Reader
    full: portable.Replay
    blind: portable.Replay

    @classmethod
    def load(
        cls,
        directory,
        signature,
        models,
        *,
        reference=portable.ROOT / "reference",
        accelerated=False,
        pilot=False,
    ):
        construct = inputs.load if accelerated else portable.Replay.load
        return cls(
            archive.Reader.load(directory, signature, pilot=pilot),
            construct(models, "sadl", reference),
            construct(models, "no_wheels", reference),
        )

    def inspect(self, method, data, stamps):
        """Exactly one view of one start. Reject additional measured signals."""
        fields = IMAGES | (
            {"gyro", "encoder"}
            if method == "measured"
            else {"gyro"}
            if method in GYRO
            else set()
        )
        if method not in METHODS or set(data) != fields:
            raise ValueError("sensor contract")
        if method == "measured":
            return Trial(method, self.full.inspect(data, stamps), None, None)
        if method == "no_wheels":
            raw = self.blind.inspect(data, stamps)
            return Trial(method, raw, None, raw)
        # Only the independent strip and its support are consumed from this
        # second projection. Zero in the mandatory rate slot is a constant.
        blank = {k: data[k] for k in sorted(IMAGES)}
        blank["gyro"] = np.zeros(20, dtype="<f4")
        portable.check(blank, stamps, wheels=False)
        rigid = self.blind.inspect(blank, stamps)
        estimate = recover(
            self.response,
            method,
            data["past"],
            gyro=data.get("gyro"),
            video=data["video"] if method in ("optical", "neural") else None,
        )
        if estimate.plausible:
            rates = estimate.signals()
        else:
            # Preserve every case in diagnostic error totals. Bound the inputs
            # to the frozen predictor, refuse the entire start in Trial.eligible
            # and record the ORIGINAL unbounded estimates for the rate audit.
            y = estimate.rates
            rates = dict(
                gyro=np.clip(y[:, 0], -8, 8).astype("<f4"),
                encoder=np.clip(y[:, 1:] / RADIUS, -20, 20).astype("<f4"),
            )
        result = self.full.inspect(blank | rates, stamps)
        return Trial(method, result, estimate, rigid)
