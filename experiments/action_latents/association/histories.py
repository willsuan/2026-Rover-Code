"""Group related camera substitutions in their original 32-scene block."""

from __future__ import annotations

from dataclasses import dataclass
import numpy as np

from . import features, motion
from .. import corpus, cache

STANDARD = ("clean", "wrong_view", "near_view")
EXTRA = ("masked", "blank", "gain", "frozen", "gyro_bias")
SENSORS = ("full", "yaw")


@dataclass(frozen=True)
class Blocks:
    vision: np.ndarray
    supported: np.ndarray
    motion: np.ndarray
    signature: str
    part: str
    change: str

    def __len__(self):
        return len(self.supported)

    def donor(self, name):
        count = len(self)
        if count % corpus.SHARD:
            raise ValueError("need complete groups")
        group = np.arange(count).reshape(-1, corpus.SHARD)
        if name == "wrong_view":
            return group[:, cache.scene_indices(corpus.SHARD, name)].ravel()
        if name == "near_view":
            return np.concatenate(
                [ids[features.closest(self.motion[ids])] for ids in group]
            )
        if name != "clean":
            raise ValueError("unexpected assignment")
        return group.ravel()


def change_video(video, name):
    if name == "clean":
        return video
    v = video.copy()
    if name == "masked":
        v[:, :, :, 24:72] = 0
    elif name == "blank":
        v.fill(0)
    elif name == "gain":
        gain = np.array([1.0, 0.88, 1.09, 0.95], np.float32)[None, :, None, None, None]
        v = np.clip((v * gain).round(), 0, 255).astype("u1")
    elif name == "frozen":
        v[:] = video[:, -1:]
    else:
        raise ValueError("unregistered camera change")
    return v


def load(root, part, *, change="clean", pilot=False):
    if change not in ("clean", *EXTRA) or change != "clean" and part != "test":
        raise ValueError("unknown intervention")
    if pilot and part not in ("fit", "dev"):
        raise ValueError("development data only")
    cfg, entries, signature = corpus.catalog(root / "source", part)
    n = cfg["groups"]
    if (
        n % corpus.SHARD
        or not pilot
        and cfg != corpus.recipe(part, corpus.COUNTS[part])
    ):
        raise ValueError("incomplete simulation population")
    volume = np.empty((n, 3, len(motion.projection().motions)), np.float32)
    valid = np.empty(n, bool)
    measured = np.empty((n, 3, 2), np.float32)
    for e in entries:
        # The only camera input is the four historical left exposures.
        raw = corpus.read(root / "source", part, e, keys=("video", "encoder", "gyro"))
        if change == "gyro_bias":
            raw["gyro"] = raw["gyro"] + np.float32(0.08)
        else:
            raw["video"] = change_video(raw["video"], change)
        for i, v in enumerate(raw["video"]):
            row = e["first"] + i
            volume[row], valid[row] = motion.surface(v)
            measured[row] = motion.increments(raw["gyro"][i], raw["encoder"][i])
    return Blocks(volume, valid, measured, signature, part, change)


def aligned(data, donors, wheels):
    if (
        donors.shape != (len(data),)
        or donors.dtype.kind not in "iu"
        or donors.min() < 0
        or donors.max() >= len(data)
    ):
        raise ValueError("invalid camera assignment")
    result = []
    for start in range(0, len(data), 128):
        sl = slice(start, start + 128)
        result.append(
            features.compare(data.vision[donors[sl]], data.motion[sl], wheels=wheels)
        )
    return np.concatenate(result)


def matrix(data, wheels):
    """Rows index measured motion, columns index candidate camera histories."""
    if (
        data.part != "fit"
        or data.change != "clean"
        or not data.supported.all()
        or len(data) % corpus.SHARD
    ):
        raise ValueError("complete supported fit data required")
    indices = np.arange(len(data)).reshape(-1, corpus.SHARD)
    blocks = []
    for ids in indices:
        c = features.compare(
            data.vision[np.tile(ids, len(ids))],
            data.motion[np.repeat(ids, len(ids))],
            wheels=wheels,
        )
        blocks.append(c.reshape(len(ids), len(ids), 3, -1))
    return np.stack(blocks)
