"""Score foreground occlusion and a separate fixed-scene virtual view."""

from __future__ import annotations
from collections import Counter
import numpy as np
from grip_depth.pair_review import geometry
from optical_release import instrument as I
from release_reference import fixture as source, rays
from table_witness import fixture as F, measure as M, plane

from .placement import NATIVE

TRAVEL_MM = 50.0
ENVELOPE_MM = 130.0


def hidden(visible):
    return [
        (i, code)
        for i, ids in enumerate(visible)
        for code in M.WITNESS
        if code not in ids
    ]


def group(sim, geom):
    if geom == sim.table:
        return "visible"
    if geom in sim.parts:
        return "tool"
    if geom in sim.obstacles:
        return "obstacle"
    if geom < 0:
        return "void"
    if (
        geom in sim.pads
        or geom == sim.bridge
        or sim.model.geom_bodyid[geom] == sim.model.body("probe").id
    ):
        return "hand"
    return "arm"


def attribution(sim, snapshot, camera, corners):
    """Identify the first surface on actual printed ink rays, for scoring only."""
    _, _, f, rig = geometry(camera)
    origin = I.ORIGIN - rig.rotation.T @ rig.translation
    mask = np.full((M.SIZE, M.SIZE), 255, np.uint8)
    F.paint(mask, corners[0], F.project(camera, corners[1]))
    v, u = np.nonzero(mask < 128)
    principal = (M.SIZE - 1) / 2
    local = np.column_stack(
        ((u - principal) / (4 * f), (v - principal) / (4 * f), np.ones(len(u)))
    )
    world = local @ rig.rotation
    directions = world / np.linalg.norm(world, axis=1, keepdims=True)
    _, ids = rays.cast(sim.model, snapshot, origin, directions)
    surfaces = Counter()
    solids = Counter()
    labels, counts = np.unique(ids, return_counts=True)
    for label, n in zip(labels, counts, strict=True):
        category = group(sim, int(label))
        surfaces[category] += int(n)
        if category not in ("visible", "void"):
            solids[sim.model.geom(int(label)).name or category] += int(n)
    pivot = snapshot.body("wrist").xpos
    delta = pivot - origin
    distances = 1000 * np.linalg.norm(
        delta - (directions @ delta)[:, None] * directions, axis=1
    )
    return dict(
        ink=len(ids),
        surfaces=dict(surfaces),
        solids=dict(solids),
        nearest_pivot_mm=float(distances.min()),
        inside_envelope=int((distances <= ENVELOPE_MM).sum()),
    )


def observe_missing(sim, snapshot, cameras, marks, visible):
    return [
        dict(
            eye=i,
            code=code,
            **attribution(sim, snapshot, cameras[i], (code, marks[code])),
        )
        for i, code in hidden(visible)
    ]


def request(cameras, depth, visible, centers=NATIVE):
    """Select a target from missing detections. Choose direction by measured depth."""
    missing = hidden(visible)
    if not missing:
        return None
    i, code = min(missing, key=lambda x: (sum(x[1] in v for v in visible), x[0], x[1]))
    target = np.array(centers[M.WITNESS.index(code)])
    origin, xy, ray = plane.geometry_grid(cameras[i])
    footprint = (np.abs(xy - target) <= M.SIDE_MM / 2 + 1).all(axis=2)
    valid = footprint & (np.isfinite(depth[i]).sum(0) >= 3)
    z = np.nanmedian(depth[i][:, valid], axis=0) if valid.any() else np.empty(0)
    blocked = xy[valid][(origin + ray[valid] * z) * 1000 >= 9]
    delta = target - blocked.mean(0) if len(blocked) else np.zeros(2)
    if np.linalg.norm(delta) < 1.0:
        delta = np.asarray(cameras[i]["rotation"])[0, :2]
    move = TRAVEL_MM * delta / np.linalg.norm(delta)
    return dict(
        eye=i, code=code, shift_mm=move.tolist(), observed_foreground=len(blocked)
    )


def virtual(sim, snapshot, cameras, layers, seed, request, *, collect=False):
    """Hypothetical sensor translation. No change to simulated mechanics."""
    if request is None:
        return None, None
    i = request["eye"]
    code = request["code"]
    eye = cameras[i]
    moved = F.shift(eye, M.Change(tuple(request["shift_mm"])))
    marks = source.corners(seed, "nominal")
    result = dict(request=request)
    images = {}
    for key, camera, layer in (
        ("repeat", eye, layers[i]),
        ("translated", moved, source.layer(sim, snapshot, moved)),
    ):
        # The extra exposure has independent noise. Both counterfactual
        # viewpoints share the same draw to isolate the geometry change.
        image, _ = source.render(camera, seed, marks, 2 + i, layer)
        measured = M.view(camera, M.decode(image))
        xy = measured.centers().get(code)
        error = (
            float(np.linalg.norm(np.subtract(xy, M.SURVEY[code])))
            if xy is not None
            else None
        )
        result[key] = dict(
            observed_mm=xy, error_mm=error, readable=error is not None and error <= 1.5
        )
        if collect:
            images[key] = (camera, image)
    return result, images
