"""Synthetic measurement source. Nothing in the observer receives these states."""

from __future__ import annotations

from collections import deque
from contextlib import contextmanager
from copy import copy
from dataclasses import dataclass
from unittest.mock import patch

import mujoco as mj
import numpy as np
from active_grasp import demo
from arm_futures import trial as T
from grip_depth import guard_trial, pair_review, scene
from grip_depth.contact import DESTINATION
from rover_replay.manip import pick_trial
from rover_replay.manip.gripper import Gripper, TABLE
from rover_replay.records import canonical, digest

ORIGIN = np.array([0.500, 0.083, TABLE])
FRAME_MS = 20
WINDOW = 5
FOLLOW_MS = 400
PUSH_START = 40
PUSH_LENGTH = 24
NEWTON = 4.0


@contextmanager
def intervention(key):
    if key == "nominal":
        yield
        return
    if key not in ("slip", "stuck"):
        raise ValueError("unknown bench intervention")
    original = guard_trial.transfer

    def execute(*args, **kwargs):
        result = original(*args, fault=key, **kwargs)
        if not result["injected"] or result["fault"] != key:
            raise ValueError("missed failure injection")
        return result

    with patch.object(guard_trial, "transfer", execute):
        yield


@dataclass(frozen=True)
class Run:
    result: dict
    witness: dict | None
    sim: object | None
    tail: tuple


def launch(item, d, key="nominal"):
    """In a dedicated process, retain the simulator and last five sampled states."""
    samples = deque(maxlen=WINDOW)
    pool = []
    observed = []
    settle = pick_trial.settle

    def remember(sim, target):
        observed.extend(samples)
        return settle(sim, target)

    class CameraGripper(Gripper):
        def __init__(self, *args, **kwargs):
            super().__init__(*args, **kwargs)
            pool.append(self)

        def sense(self):
            v = super().sense()
            samples.append((self.ms, copy(self.data)))
            return v

    with (
        patch.object(pick_trial, "Gripper", CameraGripper),
        patch.object(pick_trial, "settle", remember),
        intervention(key),
    ):
        result, witness = T.launch(item, d)
    if len(pool) > 1 or bool(witness) and len(pool) != 1:
        raise ValueError("unmatched instrumented trial")
    if observed and any(
        v[0] != p[0] or v[1].qpos[5:7].tolist() != p[8:10]
        for v, p in zip(observed, result["trace"][-len(observed) :], strict=True)
    ):
        raise ValueError("changed slide measurement")
    return Run(result, witness, pool.pop() if pool else None, tuple(observed))


def rays(camera):
    _, _, f, rig = pair_review.geometry(camera)
    v, u = np.indices((160, 160))
    local = np.stack(
        ((u - 79.5) / f, (v - 79.5) / f, np.ones_like(u)), axis=-1
    ).reshape(-1, 3)
    world = local @ rig.rotation
    norm = np.linalg.norm(world, axis=1)
    return (
        ORIGIN - rig.rotation.T @ rig.translation,
        (world / norm[:, None]).ravel(),
        norm,
    )


def axial(model, data, beam):
    """Cast actual rays against every MuJoCo solid, discarding all object labels."""
    origin, direction, norm = beam
    distance = np.empty(len(norm), np.float64)
    labels = np.empty(len(norm), np.int32)
    mj.mj_multiRay(
        model, data, origin, direction, None, 1, -1, labels, distance, len(norm), 3.0
    )
    z = (distance / norm).reshape(160, 160)
    return np.where((z > 0.20) & (z < 2.0), z, np.nan)


def expose(sim, window, cameras, seed, style):
    """AXIAL metres. Identical random draws pair counterfactual camera noise."""
    if len(window) != WINDOW:
        return None
    out = []
    blank = np.zeros((160, 160, 3), np.uint8)
    for j, camera in enumerate(cameras):
        beam = rays(camera)
        views = []
        for i, (_, data) in enumerate(window):
            raw = axial(sim.model, data, beam)
            views.append(scene._readout(blank, raw, style, seed, j, 50 + i).depth)
        out.append(views)
    return np.asarray(out, np.float32)


def force(seed):
    theta = np.random.default_rng([seed, 947111]).uniform(-np.pi, np.pi)
    return NEWTON * np.array([np.cos(theta), np.sin(theta), 0.0])


def contacts(sim, data, ms):
    for c in data.contact:
        a, b = int(c.geom1), int(c.geom2)
        if a in sim.obstacles or b in sim.obstacles:
            body = b if a in sim.obstacles else a
            return dict(ms=ms, part=sim.model.geom(body).name, kind="obstacle")
        if a in sim.pads or b in sim.pads:
            body = b if a in sim.pads else a
            return dict(ms=ms, part=sim.model.geom(body).name, kind="pad")
    return None


def pose(sim, data, ms):
    boxes = {}
    for name in demo.BOXES:
        g = sim.model.geom(name)
        boxes[name] = dict(
            center_m=data.geom_xpos[g.id].tolist(),
            size_m=(2 * g.size).tolist(),
            rotation=data.geom_xmat[g.id].reshape(3, 3).tolist(),
        )
    return dict(
        ms=ms,
        boxes=boxes,
        jaw_m=data.qpos[5:7].tolist(),
        load_m=boxes["handle"]["center_m"],
        tip_m=data.site("tip").xpos.tolist(),
    )


@dataclass(frozen=True)
class Observation:
    window: tuple
    followup: tuple
    hit: dict | None
    force_n: tuple | None

    def timestamps(self):
        return [int(t) for t, _ in self.window]


def follow(run, seed, pushed):
    """Continue only an already verified transfer. Never resume a stopped task."""
    if (
        run.result["outcome"] != "verified"
        or not run.witness
        or run.witness["phase"] != "verified"
    ):
        raise ValueError("no verified release to observe")
    sim = run.sim
    dt = round(1000 * sim.dt)
    if dt != 2 or sim.ms != run.result["elapsed_ms"] + 300:
        raise ValueError("unsupported follow-up clock")
    strength = force(seed) if pushed else np.zeros(3)
    prior = sim.data.qpos.copy()
    data = copy(sim.data)
    window = deque(maxlen=WINDOW)
    history = [pose(sim, data, sim.ms)]
    hit = None
    last = data.ctrl.copy()
    for t in range(0, FOLLOW_MS, dt):
        data.qfrc_applied[:5] = data.qfrc_bias[:5]
        data.xfrc_applied[sim.load.id, :3] = (
            strength if PUSH_START <= t < PUSH_START + PUSH_LENGTH else 0.0
        )
        mj.mj_step(sim.model, data)
        ms = sim.ms + t + dt
        if not np.array_equal(data.ctrl, last) or not np.isfinite(data.qpos).all():
            raise ValueError("hold control or integration changed")
        hit = contacts(sim, data, ms)
        if hit or (t + dt) % FRAME_MS == 0:
            window.append((ms, copy(data)))
            history.append(pose(sim, data, ms))
        if hit:
            break
    if not np.array_equal(sim.data.qpos, prior):
        raise ValueError("changed pre-intervention state")
    return Observation(tuple(window), tuple(history), hit, tuple(map(float, strength)))


def stopped(run):
    return Observation(run.tail, (), None, None)


def labels(run, observation, marker):
    """Exact endpoint for scoring. This function has no role in estimating pose."""
    snapshot = observation.window[-1][1]
    sim = run.sim
    position = snapshot.geom_xpos[sim.item]
    truth = (position[:2] - DESTINATION[:2]) * 1000
    angle = snapshot.geom_xmat[sim.item].reshape(3, 3)[:, 0]
    lower = float(
        min(
            snapshot.geom_xpos[sim.parts, 2]
            - sim.half @ abs(snapshot.body("item").xmat.reshape(3, 3)[2])
        )
        - TABLE
    )
    velocity = float(np.linalg.norm(snapshot.body("item").cvel[3:]))
    supported = (
        lower <= 0.002
        and velocity < 0.008
        and any(
            (c.geom1 == sim.table and c.geom2 in sim.parts)
            or (c.geom2 == sim.table and c.geom1 in sim.parts)
            for c in snapshot.contact
        )
    )
    verified = bool(
        run.witness
        and run.witness["phase"] == "verified"
        and run.result["outcome"] == "verified"
        and not run.result["unintended_contact"]
        and not observation.hit
        and supported
        and max(snapshot.qpos[5:7]) < 0.001
    )
    error = float(np.linalg.norm(truth - marker))
    return dict(
        xy_mm=truth.tolist(),
        yaw_rad=float(np.arctan2(angle[1], angle[0])),
        bottom_m=lower,
        speed_mps=velocity,
        supported=bool(supported),
        settled=verified,
        distance_mm=error,
        hit=verified and error <= 5.0,
        transfer=digest(canonical(run.result)),
        ledger=run.witness["phase"] if run.witness else None,
    )
