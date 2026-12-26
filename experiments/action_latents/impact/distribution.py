"""Score the predictive mixture. Never choose an expert using a known outcome."""

from __future__ import annotations

from dataclasses import dataclass
import numpy as np
from .. import assessment
from . import predictor


@dataclass(frozen=True)
class Mixture:
    events: np.ndarray  # start, action, time category incl. no strike
    probability: np.ndarray  # start, action, phase, component
    locations: np.ndarray  # plus the five state channels
    scales: np.ndarray  # metres in the radial exponential distribution

    def check(self):
        n = len(self.events)
        if (
            not n
            or self.events.shape != (n, 7, 5)
            or self.probability.ndim != 4
            or self.probability.shape[:3] != (n, 7, 4)
            or self.probability.shape[-1] not in (2, 6)
            or self.locations.shape != (*self.probability.shape, 5)
            or self.scales.shape != self.probability.shape
            or not all(
                t.dtype.kind == "f" and np.isfinite(t).all()
                for t in vars(self).values()
            )
            or self.scales.min() < 0.00149
            or abs(self.locations).max() > 100
        ):
            raise ValueError("inconsistent outcome mixture")
        for w in (self.events, self.probability):
            if (w < 0).any() or not np.allclose(w.sum(-1), 1.0, atol=1e-9, rtol=0):
                raise ValueError("mixture weights must sum to one")
        return self

    def forecast(self):
        self.check()
        mean = (self.probability[..., None] * self.locations).sum(-2)
        centered = self.locations[..., :2] - mean[..., None, :2]
        # The radial distribution has E[r^2]=6 b^2 around its own center.
        second = 6 * np.square(self.scales) + np.square(centered).sum(-1)
        scale = np.sqrt((self.probability * second).sum(-1))
        return assessment.Forecast(
            mean, self.events[..., :4].sum(-1).clip(0, 1), scale=scale
        ).check(len(mean))

    def location_loss(self, actual):
        self.check()
        if (
            actual.shape != (*self.locations.shape[:3], 5)
            or not np.isfinite(actual).all()
        ):
            raise ValueError("wrong motion reference")
        error = actual[..., None, :2] - self.locations[..., :2]
        r = np.linalg.norm(error, axis=-1)
        with np.errstate(divide="ignore"):
            weighted = (
                np.log(self.probability)
                - np.log(2 * np.pi)
                - 2 * np.log(self.scales)
                - r / self.scales
            )
        return -np.logaddexp.reduce(weighted, axis=-1)

    def event_loss(self, first):
        if (
            first.shape != self.events.shape[:2]
            or first.dtype.kind not in "iu"
            or first.min() < 0
            or first.max() > 4
        ):
            raise ValueError("wrong first contact categories")
        q = np.take_along_axis(self.events, first[..., None], axis=-1)[..., 0]
        return -np.log(q.clip(1e-100, 1.0))


def member(prediction, method):
    if method not in predictor.METHODS:
        raise ValueError("unknown model")
    # Reconstitute probabilities in double precision from the logits. This
    # preserves small classes that a subtraction from 1 could round to zero.
    odds = prediction["logit"].double()
    time = prediction["when"].double().softmax(-1) * odds.sigmoid()[..., None]
    survival = (-odds).sigmoid()[..., None]
    events = np.concatenate([time.numpy(), survival.numpy()], -1)
    if method == "single":
        hit = np.zeros_like(events[..., :4])
    elif method == "untimed":
        hit = np.broadcast_to(odds.sigmoid().numpy()[..., None], time.shape)
    else:
        hit = time.numpy().cumsum(-1).clip(0, 1)
    weights = np.stack((1 - hit, hit), -1)
    return Mixture(
        events,
        weights,
        prediction["paths"].double().numpy(),
        prediction["scales"].double().numpy(),
    ).check()


def average(members):
    if len(members) != 3:
        raise ValueError("expected the three seeds")
    return Mixture(
        np.mean([m.check().events for m in members], axis=0),
        np.concatenate([m.probability for m in members], -1) / 3,
        np.concatenate([m.locations for m in members], -2),
        np.concatenate([m.scales for m in members], -1),
    ).check()


def diagnostics(model, actual, first):
    position = model.location_loss(actual)[:, :, -1]
    time = model.event_loss(first)
    forecast = model.forecast()
    distance = np.linalg.norm(
        forecast.state[:, :, -1, :2] - actual[:, :, -1, :2], axis=-1
    )
    hit = first < 4
    report = dict(
        location_nll=assessment.stats(position),
        first_nll=assessment.stats(time),
        on_strike=assessment.stats(distance[hit]),
        no_strike=assessment.stats(distance[~hit]),
        contact_count=int(hit.sum()),
        mean_event_probability=model.events.mean((0, 1)).tolist(),
        actual_event_fraction=(
            np.bincount(first.ravel(), minlength=5) / first.size
        ).tolist(),
        conditionally_correct_phase=int(
            (hit & (model.events[..., :4].argmax(-1) == first)).sum()
        ),
    )
    return report, dict(location_nll=position.mean(1), first_nll=time.mean(1))
