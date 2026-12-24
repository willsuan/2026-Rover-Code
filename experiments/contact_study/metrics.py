"""Measure retention, misses and realized progress with one row per scene."""

from __future__ import annotations

import numpy as np

from rover_dynamics.scores import distribution, paired
from terrain_forecast.decisions import cost
from .screen import select, checked


def discrimination(score, contact):
    """Tie-inclusive precision and trapezoidal ROC at distinct score levels."""
    checked(score, contact)
    x, y = score.ravel(), contact.ravel()
    ix = np.argsort(-x, kind="stable")
    end = np.r_[np.flatnonzero(x[ix][1:] != x[ix][:-1]), len(ix) - 1]
    tp = np.cumsum(y[ix])[end]
    fp = end + 1 - tp
    pos, neg = int(tp[-1]), int(fp[-1])
    precision = tp / (end + 1)
    ap = float(np.diff(np.r_[0, tp]) @ precision / pos) if pos else None
    roc = None
    if pos and neg:
        inc = np.diff(np.r_[0, fp])
        mid = (np.r_[0, tp[:-1]] + tp) * 0.5
        roc = float(inc @ mid / (pos * neg))
    return dict(
        n=len(x),
        positives=pos,
        prevalence=pos / len(x),
        average_precision=ap,
        auroc=roc,
    )


def probability(score, contact):
    checked(score, contact)
    x = score.ravel().astype(float)
    y = contact.ravel()
    clipped = x.clip(1e-12, 1 - 1e-12)
    loss = np.where(y, -np.log(clipped), -np.log1p(-clipped))
    bins = []
    levels = np.minimum((10 * x).astype(int), 9)
    for k in range(10):
        z = levels == k
        if z.any():
            bins.append(
                dict(
                    bin=k,
                    n=int(z.sum()),
                    mean=float(x[z].mean()),
                    actual=float(y[z].mean()),
                )
            )
    return dict(
        brier=float(np.square(x - y).mean()),
        average=float(x.mean()),
        nll=float(loss.mean()),
        ece10=sum(abs(b["mean"] - b["actual"]) * b["n"] for b in bins) / len(x),
        bins=bins,
    )


def ratio(mask, base):
    if mask.shape != base.shape or mask.dtype != np.bool_ or base.dtype != np.bool_:
        raise ValueError("ratio denominator")
    denominator = int(base.sum())
    numerator = int((mask & base).sum())
    return dict(
        count=numerator,
        n=denominator,
        rate=numerator / denominator if denominator else None,
    )


def describe(x):
    return distribution(x.ravel()) if x.size else None


def explain(endpoints, truth, contact, admitted):
    """Score a held plan separately, without implicitly selecting the last action."""
    if (
        contact.dtype != np.bool_
        or contact.shape != admitted.shape
        or truth.shape != endpoints.shape
        or not np.isfinite(truth).all()
        or np.max(abs(truth)) > 20
    ):
        raise ValueError("incompatible decision outcomes")
    choice = select(endpoints, admitted)
    raw = select(endpoints, np.ones_like(admitted))
    target = cost(truth)
    has_clear = (~contact).any(1)
    has_event = contact.any(1)
    any_hit = (contact & admitted).any(1)
    clear_remaining = (~contact & admitted).any(1)
    # Compare only selected event-free drives to the cheapest event-free
    # outcome. The finite placeholder for no clear option is never scored.
    best = np.where(contact[:, None, :], 100.0, target).min(axis=-1)
    driving = ~choice.held
    valid = np.broadcast_to(driving[:, None], choice.index.shape)
    can = np.broadcast_to(has_clear[:, None], choice.index.shape)
    index = np.where(valid, choice.index, 0)
    hit = valid & np.take_along_axis(contact, index, axis=1)
    value = np.take_along_axis(target, index[:, :, None], axis=2)[:, :, 0]
    clear = valid & ~hit
    regret = value - best
    useful = clear & (regret <= 0.05)
    if np.any(regret[clear] < -1e-12) or np.any(clear & ~can):
        raise RuntimeError("invalid event-free comparator")
    all_groups = np.ones(len(contact), bool)

    def by_goal(z):
        observed = valid[:, z]
        good = clear[:, z]
        possible = can[:, z]
        return dict(
            selected=int(observed.sum()),
            contacted=ratio(hit[:, z], observed),
            event_free=ratio(good, possible),
            useful=ratio(useful[:, z], possible),
            switched=ratio(choice.index[:, z] != raw.index[:, z], observed),
            chosen_cost_m=describe(value[:, z][observed]),
            event_free_cost_m=describe(value[:, z][good]),
            event_free_regret_m=describe(regret[:, z][good]),
        )

    report = dict(
        event_admitted=ratio(any_hit, has_event),
        positive_plan_admitted=ratio(admitted, contact),
        clear_plan_retained=ratio(admitted, ~contact),
        held=ratio(choice.held, all_groups),
        held_despite_option=ratio(choice.held, has_clear),
        held_when_no_option=ratio(choice.held, ~has_clear),
        clear_choice_left=ratio(clear_remaining, has_clear),
        retained=distribution(choice.retained),
        straight=by_goal(slice(0, 1)),
        offset=by_goal(slice(1, None)),
    )
    independent = {
        "any_hit_admitted": any_hit,
        "hold": choice.held,
        "straight_contact": hit[:, 0],
        "straight_event_free": clear[:, 0],
        "straight_useful": useful[:, 0],
        "offset_contact": hit[:, 1:].mean(1),
        "offset_useful": useful[:, 1:].mean(1),
    }
    return report, independent, choice.index


def differences(data, contact, *, samples=4000):
    """Re-use the same scene draws. No tuning or refitting on these draws."""
    arms = (
        ("paired", "link"),
        ("paired", "ridge"),
        ("paired", "temporal"),
        ("paired", "blind"),
        ("ensemble", "paired"),
        ("paired", "open"),
    )
    if len(contact) < 2:
        return {}
    comparisons = {}
    for mask, names, key in (
        (
            np.ones(len(contact), bool),
            ("hold", "straight_contact", "offset_contact"),
            "overall",
        ),
        (contact.any(1), ("any_hit_admitted",), "event_scenes"),
        (
            (~contact).any(1),
            ("straight_useful", "straight_event_free", "offset_useful"),
            "available_scenes",
        ),
    ):
        if mask.sum() < 2:
            continue
        columns = [(a, b, n) for a, b in arms for n in names]
        A = {f"{a}_vs_{b}.{n}": data[a][n][mask] for a, b, n in columns}
        B = {f"{a}_vs_{b}.{n}": data[b][n][mask] for a, b, n in columns}
        # Include every selected scene exactly once before resampling.
        summary = paired(A, B, samples=samples)
        summary["scenes"] = summary.pop("drives")
        comparisons[key] = summary
    return comparisons
