"""Place level inspection cameras near three procedural foreground outcrops."""

import math
import numpy as np

from stereo_odometry.motion import invert, transform
from ..scan import Query


def requested(field, origin):
    """Scene geometry defines only camera placement, never the projected estimate."""
    targets = sorted(field.rocks[:6], key=lambda rock: rock.centre[2])[:3]
    if len(targets) != 3:
        raise ValueError("missing designed foreground blocks")
    views = []
    for index, (rock, distance) in enumerate(
        zip(targets, (1.15, 1.50, 1.85), strict=True)
    ):
        yaw = math.copysign(0.65, rock.centre[0])
        c, s = math.cos(yaw), math.sin(yaw)
        orientation = np.array([[c, 0, s], [0, 1, 0], [-s, 0, c]])
        forward = orientation[:, 2]
        entering = rock.planes[:, :3] @ (-forward)
        mask = entering > 1e-5
        edge = np.min(rock.planes[mask, 3] / entering[mask])
        centre = rock.centre * [1.0, -1.0, 1.0]
        position = centre - (edge + distance) * forward
        # Avoid putting the camera inside the terrain or a different boulder.
        floor = field.elevation(
            np.array([[position[0]]], np.float32), np.array([[position[2]]], np.float32)
        )
        position[1] = min(position[1], -float(floor[0, 0]) - 0.25)
        for other in field.rocks:
            if np.all(
                other.planes[:, :3] @ (position * [1, -1, 1] - other.centre)
                <= other.planes[:, 3]
            ):
                break
        else:
            pose = transform(orientation, position)
            views.append(Query(index, distance, pose, invert(pose) @ origin))
    return views
