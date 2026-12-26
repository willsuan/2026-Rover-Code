"""Freeze all camera-only routing decisions before an arm result is available."""

from __future__ import annotations

from collections import Counter
from dataclasses import asdict, dataclass

from grip_recourse import reader as G
from rover_replay.records import canonical, digest
from wrist_search import reader as W


POLICIES = ("fixed", "turn", "contact", "combined")


def command(option):
    if option is None:
        return None
    d = option.release
    if not d.proposed or not d.landing.allowed:
        raise ValueError("unexpected withheld proposal")
    return dict(
        pick=asdict(d.choice.pick),
        landing=list(d.landing.offset_m),
        turn=d.landing.turn_rad,
        axes=W.C.axes(d).tolist(),
    )


def key(option):
    return digest(canonical(command(option))) if option is not None else None


@dataclass(frozen=True)
class Plan:
    observation: dict
    choices: dict

    def record(self):
        actions = {}
        chosen = {}
        for method in POLICIES:
            selected = self.choices[method]
            chosen[method] = signature = key(selected)
            if signature is None:
                continue
            entry = dict(
                command=command(selected),
                error_mm=selected.error_mm,
                radius_mm=selected.radius_mm,
            )
            if actions.setdefault(signature, entry) != entry:
                raise ValueError("same pose with different predictions")
        return dict(**self.observation, choices=chosen, actions=actions)


def plan(views, readers, marker):
    """Exactly one initial observation. Never replan an already admitted grip."""
    q = W.R.marker(marker)
    scene = W.E.observe(*views, readers)
    families, calls = W.review(scene, q, readers.model, methods=("fixed", "coarse"))
    fixed, turn = calls["fixed"], calls["coarse"]
    source = scene.source
    if (fixed is not None) != source.proposed or (turn is None) != (fixed is None):
        raise ValueError("unexpected wrist coverage")
    selected, reconsidered = None, None
    if source.reason in G.RECONSIDER:
        counts = Counter()
        origin, options = G.alternatives(views, source, readers, q, counts)
        checks = G.Plan(source, None, origin, options, dict(counts))
        index = G.indices(options)["first"]
        reconsidered = dict(
            counts=dict(counts),
            selected=index,
            original=origin,
            all_candidates=digest(canonical(checks.record())),
            candidate=options[index].record() if index is not None else None,
        )
        if index is not None:
            selected = options[index].choice
    observation = dict(
        capture=digest(canonical(views[0])),
        marker_mm=q.tolist(),
        grip=W.recording.describe(source),
        wrist=families.get("camera"),
        reconsidered=reconsidered,
    )
    return Plan(
        observation,
        dict(
            fixed=fixed,
            turn=turn,
            contact=fixed if fixed is not None else selected,
            combined=turn if fixed is not None else selected,
        ),
    )
