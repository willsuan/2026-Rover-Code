"""The existing stereo and targeted dual readers see all 10 Hz exposures."""

from __future__ import annotations

import numpy as np

from ground_motion import inputs, native, observer as ground
from progress_response import profile
from visual_motion import optical, imu, profile as rig
from wheel_localization import signals

NAMES = ("stereo", "targeted")


def evaluate(up, commands, gyro, frames):
    """Shared optical measurements with the same command and gyro sequence."""
    mount = rig.load()[1]
    stereo = optical.Observer(mount)
    stereo.start(frames[0])
    floor = ground.Observer(mount, None if frames[0] is None else frames[0].left)
    floor.geometry = native.Native(mount)
    attitude = imu.Attitude(up)
    seen = {k: [] for k in ("raw", "ground", "images", "quality")}
    for j, image in enumerate(frames[1:]):
        t = imu.BLOCK * j
        angular = attitude.advance(gyro[t : t + imu.BLOCK + 1])
        data = stereo.observe(j + 1, image, angular)
        direct, _ = floor.update(j + 1, None if image is None else image.left, angular)
        seen["images"].append(data.solutions)
        seen["quality"].append(data.quality)
        seen["ground"].append(direct)
        seen["raw"].append(
            [*commands[t : t + imu.BLOCK].mean(0), angular.angle / signals.DT]
        )
    records = {k: np.array(v, np.float32)[None] for k, v in seen.items()}
    z = inputs.prepare(records, "dual")
    dual = profile.load().observer(z)
    p = np.stack(
        [
            signals.integrate(v, z.omega)[0]
            for v in (z.choices[..., 2, :], dual.velocity)
        ]
    )
    return p.astype(float), z.mask[0, :, 1:]
