"""Assisted service fixture with an independent travel and indicator witness."""

from dataclasses import asdict, replace
import random

from .clock import Stamp
from .manip.service import CONTROLS, Profile, Service, Changeover, Handoff, Reading
from .records import natural, canonical, digest

FAULTS = (
    "none",
    "no_rest",
    "wrong_calibration",
    "late",
    "video",
    "base",
    "force",
    "torque",
    "stale",
    "replay",
    "alignment",
    "operator",
    "blocked",
    "indicator",
    "unreleased",
    "dependent",
    "wrong_unit",
    "jam",
)


def trial(seed=334, fault="none", *, detail=False, control="button"):
    if control not in CONTROLS or fault not in FAULTS:
        raise ValueError("scenario")
    rng = random.Random(natural(seed))
    spec = CONTROLS[control]
    profile = Profile(1, 8, spec.tool, "test-" + spec.tool, 7.0, 0.40)
    change = Changeover(0, 7, profile)
    trace = []
    state = None
    ms = 0
    for i, (event, who) in enumerate(change.requirements):
        ms += rng.randrange(3500, 38000)
        if event == "mount":
            ms += rng.randrange(90000, 160000)
        if fault == "late" and i == 6:
            ms = 600000
        proof = Handoff(
            Stamp(1, ms - 5),
            profile.generation,
            event,
            who,
            "prior"
            if fault == "wrong_calibration" and event == "calibration"
            else profile.fingerprint,
            not (fault == "no_rest" and event == "rest"),
        )
        trace.append(dict(ms=ms, kind="handoff", fields=asdict(proof)))
        try:
            change.present(ms, proof)
        except ValueError:
            break
    elapsed = ms
    if change.ready(ms):
        state = Service(ms + 20, change, control)
        travel = spec.start
        previous = None
        activated = False
        for seq in range(1, 60):
            ms += 40
            t = max(0.0, min(1.0, (seq - 2) / 12))
            old = travel
            fraction = t * t * (3 - 2 * t)
            if fault == "jam":
                fraction = min(fraction, 0.42)
            travel = spec.start + fraction * (spec.end - spec.start)
            if spec.returns and seq >= 15:
                travel = spec.start
            released = seq == 1 or seq >= 15
            if fault == "unreleased" and seq >= 15:
                released = False
            # A separate fixture switch latches on travel, not a software request.
            activated = activated or (
                abs(travel - spec.end) <= spec.tolerance and fault != "indicator"
            )
            x = Reading(
                Stamp(1, ms - 1),
                seq,
                Stamp(1, ms - 13),
                profile.fingerprint,
                control,
                travel,
                spec.unit,
                0.0 if released else rng.uniform(0.75, 2.7),
                0.0 if released else rng.uniform(0.03, 0.19),
                rng.uniform(0.0, 0.0014),
                (travel - old) / 0.04,
                True,
                True,
                True,
                True,
                released,
                spec.outcome if activated else "initial",
                "fixture-sensor",
                spec.inventory,
            )
            if seq == 6:
                params = {
                    "video": dict(video_stamp=Stamp(1, ms - 95)),
                    "base": dict(base_still=False),
                    "force": dict(force_n=7.1),
                    "torque": dict(torque_nm=0.41),
                    "stale": dict(profile="previous"),
                    "replay": dict(stamp=previous.stamp, sequence=previous.sequence),
                    "alignment": dict(alignment_m=0.0025),
                    "operator": dict(operator_present=False),
                    "blocked": dict(clear=False),
                    "dependent": dict(indicator_source="controller"),
                    "wrong_unit": dict(unit="counts"),
                }
                x = replace(x, **params.get(fault, {}))
            previous = x
            trace.append(dict(ms=ms, kind="fixture", fields=asdict(x)))
            if state.update(ms, x) in ("held", "verified"):
                break
        if state.phase not in ("held", "verified"):
            state.tick(ms + 100)
    return dict(
        scope="assisted-synthetic-only",
        seed=seed,
        fault=fault,
        control=control,
        changeover_ms=elapsed,
        profile=asdict(profile),
        phase=state.phase if state else "held",
        reason=state.reason if state else change.reason,
        peak_force_n=state.peak_force if state else None,
        peak_torque_nm=state.peak_torque if state else None,
        transitions=state.transitions if state else [],
        trace_sha256=digest(canonical(trace)),
        **(dict(trace=trace) if detail else {}),
    )
