"""Export the actual simulator geometry and rigid transforms to a replay."""

import mujoco as mj
import numpy as np

SHAPES = {
    int(mj.mjtGeom.mjGEOM_SPHERE): "sphere",
    int(mj.mjtGeom.mjGEOM_BOX): "box",
    int(mj.mjtGeom.mjGEOM_CAPSULE): "capsule",
    int(mj.mjtGeom.mjGEOM_CYLINDER): "cylinder",
}


def fixture(model):
    parts = []
    for i in range(model.ngeom):
        g = model.geom(i)
        if g.name == "ground":
            continue
        body = int(g.bodyid[0])
        parts.append(
            dict(
                id=g.name or model.body(body).name,
                body=body - 1,
                kind=SHAPES[int(g.type[0])],
                size=g.size.tolist(),
                p=g.pos.tolist(),
                q=g.quat[[1, 2, 3, 0]].tolist(),
            )
        )
    names = [model.body(i).name for i in range(1, model.nbody)]
    if names[0] != "base_link" or len({p["id"] for p in parts}) != len(parts):
        raise ValueError("mechanism identity")
    return dict(names=names, parts=parts, mass=float(mj.mj_getTotalmass(model)))


def poses(model, qpos):
    # xquat uses scalar first. Save x,y,z,w for WebGL. Sign changes between
    # samples are benign when drawing shortest-arc interpolated rotations.
    d = mj.MjData(model)
    rows = np.empty((len(qpos), model.nbody - 1, 7))
    for f, angles in zip(rows, qpos):
        d.qpos[:] = angles
        mj.mj_kinematics(model, d)
        f[:, :3] = d.xpos[1:]
        f[:, 3:] = d.xquat[1:][:, [1, 2, 3, 0]]
    if np.min(abs((rows[1:, :, 3:] * rows[:-1, :, 3:]).sum(2))) < 0.70:
        raise ValueError("increase replay sample rate")
    return rows.reshape(len(rows), -1).round(6).tolist()
