"""Offline views of one pre-decision instant. No future sensor data enters a check."""

from __future__ import annotations
from dataclasses import dataclass
from pathlib import Path
import numpy as np
from rover_dynamics.observations import History
from .. import portable
from ..association import detector
from ..efficient.decision import Gate
from ..missing_rates import replay
from . import geometry

STATUS = ("consistent-motion", "unresolved", "conflict", "unsupported")
LOCKS = {
    "primary": "462980696e02bb7885f2052ccaa308bca6c6eb4f83e3e41e4be96995c130c6d1",
    "video": "a1b04ed295a79b99f9b408ca9dbfe942db9d71647d6947125e17bf9cdcf66b0e",
    "risk": "a04be40b029a56ca915c1312e4ac4540ce87437789f55b4567133938b3bedb68",
    "rates": "359a33ac626f3a639e7a9d1982a7f0dd40b500b5e373e287742fc18170a579d7",
    "selection": "ccb7c4a28ad4475a8214afd45a937d960964f70c02a369eed98e0826e900989a",
    "levels": "213cdd3998bb2b713ad607f9f04632acc8a7dc28d899650462c663300e17ccc4",
    "association": "5bff111069a9f72aade022feeb6a35716d34109781cb82b0d851108f2aa1b7e5",
    "alarm": "c59133ab3f817f93fc1d96d918a0f7a1f84d20c23d36435cc9ed53866d46a54e",
}


@dataclass(frozen=True)
class Inputs:
    models: Path
    reference: Path
    rates: Path
    weights: Path
    original: Path
    previous: Path
    alarm: Path


def visual(data, fault):
    """Apply the same block-local intervention even without an encoder field."""
    from .. import cache

    if fault not in ("clean", "wrong_view", "masked", "blank"):
        raise ValueError("unregistered intervention")
    if "encoder" in data:
        return cache.intervene(data, fault)
    from ..missing_rates import cases

    return cases.intervene(data, "test" if fault == "clean" else fault, 0)


def adaptive(planner, data):
    h = History(data["past"][None], data["encoder"][None], data["gyro"][None])
    h.validate()
    return planner.motion.condition(h).predict(data["plans"]).path.astype("<f4")


def clearances(planner, data, rates, support):
    plane = planner.backend.project(data["disparity"])
    if plane.reason or not support.any():
        if support.any():
            raise ValueError("unsupported ground plane")
        return geometry.Proximity(np.ones(7), np.ones(7)), np.ones(7)
    prior = adaptive(planner, data | rates)
    return (
        geometry.proximity(plane.field, prior),
        geometry.proximity(
            plane.field, geometry.filtered(data["past"], data["plans"])
        ).swept
        if "encoder" not in data
        else None,
    )


@dataclass(frozen=True)
class Evaluator:
    system: replay.System
    fixed: dict
    record: dict
    monitor: dict

    @classmethod
    def load(cls, paths):
        from ..association import study as match
        from ..missing_rates import study as rates
        import cv2

        cv2.setNumThreads(1)
        cv2.ocl.setUseOpenCL(False)
        if LOCKS["primary"] != portable.PRIMARY:
            raise ValueError("different primary forecast")
        selected = rates.release(LOCKS["rates"], LOCKS["selection"], LOCKS["video"])
        limits = rates.cutoffs(paths.previous, LOCKS["levels"], selected)
        gate = Gate.load(paths.original, LOCKS["risk"], LOCKS["video"], "sadl")
        fixed = dict(
            strip=vars(gate.height),
            risk=vars(gate.strike),
            estimated=limits["mixture"]["geometry"],
            rigid=limits["no_wheels"]["geometry"],
            estimated_risk=limits["mixture"]["risk"],
        )
        digest, models, info = match.selection(
            paths.weights, LOCKS["primary"], LOCKS["video"], LOCKS["association"]
        )
        full = match.read(paths.alarm, LOCKS["alarm"], digest, info)["levels"]["full"]
        record = dict(
            wheels=True, method=full["method"], level=full["levels"][full["method"]]
        )
        system = replay.System.load(
            paths.rates,
            LOCKS["rates"],
            paths.models,
            reference=paths.reference,
            accelerated=True,
        )
        return cls(system, fixed, record, models["full"])

    def inspect(self, sample, *, wheels):
        if type(wheels) is not bool or ("encoder" in sample) != wheels:
            raise ValueError("unexpected rate budget")
        result = self.system.inspect(
            "measured" if wheels else "mixture", sample, portable.STAMP
        )
        planner = self.system.full.reader.base.planner
        estimate = result.estimate
        rates = estimate.signals() if not wheels and estimate.plausible else {}
        if not wheels and not rates and result.eligible.any():
            raise ValueError("unsupported estimates admitted")
        distance, independent = clearances(planner, sample, rates, result.eligible)
        f = result.review.forecast
        row = dict(
            state=f.state[0],
            risk=f.probability[0],
            support=result.eligible,
            strip=result.review.strip,
            sweep=distance.swept,
        )
        if not wheels:
            return dict(**row, rigid=result.rigid.strip, command=independent)
        evidence = detector.inspect(
            sample["video"],
            sample["gyro"],
            encoder=sample["encoder"],
            record=self.record,
            model=self.monitor,
        )
        return dict(
            **row,
            poses=distance.poses,
            alarm=np.uint8(STATUS.index(evidence.status)),
            disagreement=np.float64(evidence.disagreement or 0.0),
        )
