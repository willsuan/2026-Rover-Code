"""Read a short, stationary ROS 2 sensor recording into an offline replay run.

No node, discovery, bag playback or use of robot middleware. Only the three
explicitly named topics are deserialized. Inputs must be trusted local files.
"""

import argparse
from collections import Counter, deque
from dataclasses import asdict
import json
from pathlib import Path
from tempfile import TemporaryDirectory

import cv2 as cv
import numpy as np
from rosbags.rosbag2 import Reader
from rosbags.typesys import Stores, get_typestore

from post_replay import MS, Camera, Replay

TYPES = {'image': 'sensor_msgs/msg/Image', 'depth': 'sensor_msgs/msg/Image',
         'info': 'sensor_msgs/msg/CameraInfo'}
GRAY = {'rgb8': cv.COLOR_RGB2GRAY, 'bgr8': cv.COLOR_BGR2GRAY,
        'rgba8': cv.COLOR_RGBA2GRAY, 'bgra8': cv.COLOR_BGRA2GRAY}


def _stamp(msg):
    t = msg.header.stamp
    if t.sec < 0 or not 0 <= t.nanosec < 1_000_000_000:
        raise ValueError('invalid source clock')
    return t.sec * 1_000_000_000 + t.nanosec


def _pixels(msg, dtype, channels):
    """Respect row padding and byte order even for 16/32-bit depth."""
    if msg.is_bigendian not in (0, 1):
        raise ValueError('invalid endianness')
    dt = np.dtype(dtype).newbyteorder('>' if msg.is_bigendian else '<')
    h, w, step = msg.height, msg.width, msg.step
    row_bytes = w * dt.itemsize * channels
    if min(h, w) <= 0 or step < row_bytes or step * h != msg.data.nbytes:
        raise ValueError('image stride or buffer mismatch')
    shape = (h, w) if channels == 1 else (h, w, channels)
    strides = (step, dt.itemsize) if channels == 1 else (step, dt.itemsize * channels, dt.itemsize)
    return np.ndarray(shape, dtype=dt, buffer=msg.data, strides=strides)


def _gray(msg):
    if msg.encoding == 'mono8':
        return _pixels(msg, 'u1', 1)
    if msg.encoding not in GRAY:
        raise ValueError('expected rectified mono8, RGB(A)8 or BGR(A)8')
    channels = 4 if 'a' in msg.encoding else 3
    return cv.cvtColor(_pixels(msg, 'u1', channels), GRAY[msg.encoding])


def _depth(msg, units):
    if msg.encoding == '32FC1' and units == 'axial_m':
        return _pixels(msg, 'f4', 1).astype(np.float32, copy=False)
    if msg.encoding == '16UC1' and units == 'axial_mm':
        return _pixels(msg, 'u2', 1).astype(np.float32) / np.float32(1000.0)
    raise ValueError('depth encoding disagrees with declared axial units')


def _camera(info):
    projection = np.asarray(info.p).reshape(3, 4)
    roi = info.roi
    if info.binning_x > 1 or info.binning_y > 1 or any(
        (roi.x_offset, roi.y_offset, roi.width, roi.height, roi.do_rectify)
    ):
        raise ValueError('cropped or binned modes need a separate calibration')
    if not np.isfinite(info.k).all() or info.k[0] <= 0 or info.k[4] <= 0:
        raise ValueError('uncalibrated camera')
    p = projection
    camera = Camera(info.width, info.height, float(p[0, 0]), float(p[1, 1]),
                    float(p[0, 2]), float(p[1, 2]))
    if not np.allclose(p, np.column_stack((camera.matrix(), np.zeros(3))), atol=1e-7, rtol=0):
        raise ValueError('expected rectified left projection')
    return camera


def _profile(profile):
    required = ('run', 'serial', 'frame', 'calibration', 'epoch', 'marker_id', 'edge_m')
    spec = {key: profile[key] for key in required}
    spec.update(format='rectified-axial-metres-v1', observations=[])
    if profile.get('fixture') is not None or profile.get('rectified_registered') is not True:
        raise ValueError('requires confirmed rectified and registered images')
    if profile.get('same_clock') is not True:
        raise ValueError('confirm capture and recorder clock mapping first')
    bound = profile['clock_bound_ns']
    if type(bound) is not int or not 0 <= bound <= 2 * MS:
        raise ValueError('a measured combined clock bound is required')
    names = [profile['topics'][k] for k in TYPES]
    if len(set(names)) != 3 or any(not s.startswith('/') or len(s) < 2 for s in names):
        raise ValueError('provide three distinct absolute topic names')
    return spec


def _triples(messages, profile, counts):
    """Pair chronologically, with no look-ahead reuse or last-good substitution."""
    queues = {k: deque() for k in TYPES}
    last = {k: 0 for k in TYPES}
    for key, receipt, msg in messages:
        t = _stamp(msg)
        if t <= last[key]:
            raise ValueError('missing, repeated or reversed capture stamp on ' + key)
        if msg.header.frame_id != profile['frame']:
            raise ValueError('unexpected optical frame on ' + key)
        last[key] = t
        counts['read_' + key] += 1
        queues[key].append((t, receipt, msg))
        if len(queues[key]) > 6:
            queues[key].popleft()
            counts['overflow_' + key] += 1
        while all(queues.values()):
            image, info, depth = (queues[k][0][0] for k in ('image', 'info', 'depth'))
            if image != info:
                drop = 'image' if image < info else 'info'
            elif abs(depth - image) > 10 * MS:
                drop = 'depth' if depth < image else 'image'
            else:
                yield {k: q.popleft() for k, q in queues.items()}
                continue
            queues[drop].popleft()
            counts['unmatched_' + drop] += 1
    for k, q in queues.items():
        counts['unmatched_' + k] += len(q)


def _messages(reader, topics):
    store = get_typestore(Stores.ROS2_HUMBLE)
    mapping = {topics[k]: k for k in TYPES}
    selected = [c for c in reader.connections if c.topic in mapping]
    if (len(selected) != 3 or {c.topic for c in selected} != set(mapping)
            or any(c.msgtype != TYPES[mapping[c.topic]] for c in selected)):
        raise ValueError('need one connection per selected image, depth and CameraInfo topic')
    for conn, receipt, data in reader.messages(connections=selected):
        yield mapping[conn.topic], receipt, store.deserialize_cdr(data, conn.msgtype)


def _write(folder, profile, source, limit):
    spec = _profile(profile)
    counts = Counter()
    camera = None
    modes = None
    for group in _triples(source, profile, counts):
        image_t, _, image = group['image']
        depth_t, _, depth = group['depth']
        _, _, info = group['info']
        now = max(t for _, t, _ in group.values())
        current = _camera(info)
        if not camera:
            camera = current
            modes = (image.encoding, depth.encoding)
            spec.update(asdict(current))
            Replay(spec)  # Check the same run and marker metadata as the consumer.
        if current != camera or modes != (image.encoding, depth.encoding):
            raise ValueError('calibration or encoding changed within run')
        if any((m.height, m.width) != (camera.height, camera.width) for m in (image, depth)):
            raise ValueError('registration dimensions differ')
        sample = f'pair_{len(spec["observations"]):06d}'
        name = sample + '.npz'
        np.savez(folder / name, gray=_gray(image), z_m=_depth(depth, profile['depth_units']))
        spec['observations'].append(
            dict(sample=sample, file=name, frame=spec['frame'], epoch=spec['epoch'],
                 calibration=spec['calibration'], image_ns=image_t, depth_ns=depth_t,
                 use_ns=now, clock_bound_ns=profile['clock_bound_ns']))
        counts['pairs'] += 1
        if counts['pairs'] == limit:
            counts['limit_reached'] = 1
            break
    if not counts['pairs']:
        raise ValueError('no matched triples with exact image/CameraInfo stamps')
    for name, value in [('run', spec), ('extraction', dict(counts=counts, profile=profile))]:
        (folder / (name + '.json')).write_text(json.dumps(value, indent=2, allow_nan=False) + '\n',
                                              encoding='utf-8')
    return counts


def extract(bag, profile, out, limit=120):
    """Publish only a complete extract, never modify the bag or replace a run."""
    if limit < 1:
        raise ValueError('pair limit must be positive')
    destination = Path(out)
    if destination.is_symlink():
        raise ValueError('expected a new directory, not a symbolic link')
    destination = destination.resolve()
    path = Path(bag).resolve()
    if path == destination or path in destination.parents:
        raise ValueError('save outside the source recording')
    if destination.exists():
        raise FileExistsError(destination)
    destination.parent.mkdir(parents=True, exist_ok=True)
    with TemporaryDirectory(dir=destination.parent) as tmp:
        folder = Path(tmp) / 'extract'
        folder.mkdir()
        with Reader(path) as reader:
            stats = _write(folder, profile, _messages(reader, profile['topics']), limit)
        folder.rename(destination)
    return dict(stats)


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('bag', type=Path)
    parser.add_argument('--profile', required=True, type=Path)
    parser.add_argument('--out', required=True, type=Path)
    parser.add_argument('--limit', type=int, default=120)
    opts = parser.parse_args()
    configuration = json.loads(opts.profile.read_text(encoding='utf-8'))
    print(json.dumps(extract(opts.bag, configuration, opts.out, opts.limit), indent=2))
