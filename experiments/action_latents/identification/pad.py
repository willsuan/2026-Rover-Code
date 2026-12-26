"""An independent simulated calibration on the corresponding vehicle's flat ground."""

from __future__ import annotations
import numpy as np
from rover_replay.records import natural
from contact_study import replay, scenarios
from rover_dynamics.run import Motor, Rig
from .. import corpus
from . import design

SIGNATURE = "dcf394fe126ee8609e8680807125ba8ed65345b8c67644c934a748b15a15c544"
COLUMNS = (
    "farthest_m",
    "yaw_peak_rad",
    "tilt_peak_rad",
    "minimum_load_n",
    "peak_torque_nm",
    "contact_peak_n",
    "distance_2s_m",
    "yaw_2s_rad",
    "speed_2s_mps",
    "distance_3s_m",
    "yaw_3s_rad",
    "speed_3s_mps",
    "angular_2s_rad_s",
    "angular_3s_rad_s",
    "low_load_ticks",
)
PARTS = ("fit", "dev", "calibration", "test", "geometry", "lag_grip")


def configuration():
    controls, stamp = design.frozen()
    if stamp != SIGNATURE:
        raise ValueError("unregistered simulation profile")
    return np.pad(controls, ((0, 0), (0, 10), (0, 0)))


def initial(rig):
    import mujoco as mj

    spec = mj.mjtState.mjSTATE_INTEGRATION
    state = np.empty(mj.mj_stateSize(rig.model, spec))
    mj.mj_getState(rig.model, rig.data, state, spec)
    return state


def sample(rig, commands):
    import _rate_sampler

    state = initial(rig)
    servo = replay.servos(rig, commands)
    replay.validate(rig, state, servo)
    traces, contact = _rate_sampler.record(rig.model, state, servo)
    n, t = servo.shape[:2]
    if (
        traces.shape != (n, t + 1, 45)
        or contact.shape != (n, t, replay.PER_TICK)
        or not np.isfinite(traces).all()
        or not np.isfinite(contact).all()
        or np.min(contact) < 0
        or np.max(abs(np.linalg.norm(traces[:, :, 3:7], axis=-1) - 1)) > 1.0e-7
        or not np.array_equal(state, initial(rig))
    ):
        raise ValueError("bad pad states or mutated issuing rig")
    return traces, contact


def angles(states):
    """Project the world-space forward axis and its derivative, in rad and rad/s."""
    w, x, y, z = np.moveaxis(states[..., 3:7], -1, 0)
    p, q = np.moveaxis(states[..., 21:23], -1, 0)
    u = 1 - 2 * (y * y + z * z)
    v = 2 * (x * y + w * z)
    du = 2 * (x * y - w * z) * q - 2 * (x * z + w * y) * p
    dv = (1 - 2 * (x * x + z * z)) * q - 2 * (y * z - w * x) * p
    norm = u * u + v * v
    if np.min(norm) < 0.05:
        raise ValueError("undefined projected heading")
    return np.unwrap(np.arctan2(v, u), axis=-1), (u * dv - v * du) / norm


def summarize(states, force):
    if states.shape != (4, 151, 45) or force.shape != (4, 150, 11):
        raise ValueError("expected complete pad test")
    yaw, g = angles(states)
    distance = np.linalg.norm(states[:, :, :2] - states[:, :1, :2], axis=2)
    speed = np.linalg.norm(states[:, :, 17:19], axis=2)
    heading = abs(yaw - yaw[:, 0:1])
    tilt = np.arccos(
        np.clip(1 - 2 * (states[:, :, 4] ** 2 + states[:, :, 5] ** 2), -1.0, 1.0)
    )
    loads = states[:, :, 39:45].min(2)
    summary = np.column_stack(
        [
            distance.max(1),
            heading.max(1),
            tilt.max(1),
            loads.min(1),
            abs(states[:, :, 33:39]).max((1, 2)),
            force.max((1, 2)),
            distance[:, 100],
            heading[:, 100],
            speed[:, 100],
            distance[:, -1],
            heading[:, -1],
            speed[:, -1],
            abs(g[:, 100]),
            abs(g[:, -1]),
            (loads < 1).sum(1),
        ]
    )
    if not np.isfinite(summary).all():
        raise ValueError("pad results not finite")
    return g[:, 5:101:5], summary


def disturb(clean, part, i):
    # Matched noise draws on all four profiles and on physically paired shifts.
    group = "test" if part in ("geometry", "lag_grip") else part
    rng = np.random.default_rng([418351, PARTS.index(group), i])
    return (
        clean + rng.normal(0, design.ZERO_SD) + rng.normal(0, design.WHITE_SD, 20)
    ).astype("<f4")


def generate(part, i, commands, *, detail=False):
    if part not in PARTS:
        raise ValueError("unknown drive population")
    natural(i, 0, corpus.COUNTS[part] - 1)
    example = scenarios.scenario(corpus.SEED, part, i)
    plain = example.variants[0]
    if plain.patches:
        raise ValueError("calibration pad must be clear")
    rig = Rig(plain, Motor(**example.motor))
    states, contact = sample(rig, commands)
    actual, results = summarize(states, contact)
    obs = disturb(actual, part, i)
    row = dict(
        past=example.past,
        plans=example.plans,
        gyro=obs,
        actual=actual.astype("<f4"),
        metrics=results,
    )
    return (row, states, contact) if detail else row
