"""Check pose and load sampling against independent observation and force readers."""

from __future__ import annotations

from types import SimpleNamespace
import numpy as np
from contact_study import replay, scenarios
from rover_dynamics.run import Rig, Motor
from .. import corpus
from . import pad


def verify():
    case = scenarios.scenario(corpus.SEED, "fit", 0)
    summary = []
    for scene, controls in (
        (case.variants[0], pad.configuration()),
        (case.variants[1], np.pad(case.plans, ((0, 0), (0, 10), (0, 0)))),
    ):
        rig = Rig(scene, Motor(**case.motor))
        states, force = pad.sample(rig, controls)
        ref = replay.roll(rig, SimpleNamespace(state=pad.initial(rig)), controls)
        if not np.array_equal(states[:, :, :17], ref.qpos) or not np.array_equal(
            force, ref.force
        ):
            raise ValueError("pose or contact mismatch")
        _, yaw = pad.angles(states)
        worst = 0.0
        for i, profile in enumerate(controls):
            trace = rig.run(profile.repeat(5, axis=0))
            for expected, read in [
                (trace.qpos, states[i, :, :17]),
                (trace.torque, states[i, :, 33:39]),
                (trace.normal, states[i, :, 39:]),
            ]:
                if not np.array_equal(expected, read):
                    raise ValueError("mechanical telemetry mismatch")
            worst = max(worst, float(np.max(abs(trace.twist[:, 2] - yaw[i]))))
        if worst > 1.0e-12:
            raise ValueError("angular rate mismatch")
        summary.append((len(controls), worst, float(force.max())))
    if summary[0][-1] > 1 or summary[1][-1] <= 1:
        raise ValueError("missing sign of the active contact control")
    return summary


if __name__ == "__main__":
    print(verify())
