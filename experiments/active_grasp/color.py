"""Single-branch execution of the earlier RGB and range search.

Use one registration for the initial and longer decisions. Compute coarse
alternatives only after a height veto. Stop after the first eligible option.
The comparison checks against the full earlier study independently.
"""

from __future__ import annotations

from collections import Counter
from dataclasses import dataclass

from grasp_revisit import policy as P
from grip_depth import clearance, placement
from grip_search import choose as B
from near_surface import landing as L


@dataclass(frozen=True)
class Prior:
    adaptive: P.Inspection
    decision: P.Inspection
    final: P.Inspection | None


def search(record, rgb, depth, readers):
    models, rule, screen = readers
    if not rule.key or screen.height_key != rule.key:
        raise ValueError("different height calibration")
    final = None

    def examine(refine, *, revisit=True):
        def later():
            nonlocal final
            result = P.inspect(
                record.final, models.head, models.surface, refine=refine, frames=9
            )
            if refine:
                final = result
            return record.final, result

        first = P.inspect(
            record.initial, models.head, models.surface, refine=refine, frames=5
        )
        if not revisit:
            return first
        return P.finish(first, record.missing, record.initial, later)

    parent = examine(True)

    def stop():
        return Prior(parent, B.decline(parent, "parent_declined"), final)

    if not parent.proposed:
        return stop()
    n = parent.frames
    pair = record.initial if n == 5 else record.final
    try:
        height = rule.observe(pair)
        status = rule.status("height", height.measure(parent.choice.pick.chosen))
    except ValueError:
        return stop()

    def candidates(d):
        for option in B.candidates(pair, record, d, models, height, rule, Counter()):
            yield option.inspection

    first = parent
    if status == "veto":
        alt = examine(False, revisit=n == 9)
        ok = False
        if alt.proposed and alt.frames == n:
            try:
                signals = height.measure(alt.choice.pick.chosen)
            except ValueError:
                signals = None
            ok = rule.status("height", signals) == "retained"
        first = alt if ok else next(candidates(parent), None)
        if first is None:
            return stop()
    elif status != "retained":
        return stop()

    try:
        seen = screen.observe(pair, rgb[:, :n], depth[:, :n])
        veto = seen.veto("color", first.choice.pick.chosen)
    except ValueError:
        return Prior(parent, B.decline(first, "unsupported"), final)
    points = clearance.cloud(pair)
    extra = seen.obstacles("color")

    def place(d):
        return L.replan(d, placement.background(points, d.choice.pick), extra)

    proposal = place(first)
    if not veto:
        return Prior(parent, proposal, final)
    if proposal.proposed:
        for d in candidates(first):
            try:
                if seen.veto("color", d.choice.pick.chosen):
                    continue
            except ValueError:
                continue
            alternative = place(d)
            if alternative.proposed:
                return Prior(parent, alternative, final)
    return Prior(parent, B.decline(first, "pickup_veto"), final)
