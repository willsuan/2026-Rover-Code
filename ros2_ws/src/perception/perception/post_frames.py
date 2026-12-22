"""Sensor message conversion and bounded pairing shared by ROS and recorded bags."""

from collections import Counter, deque

import cv2 as cv
import numpy as np

from .post_observation import Camera

MS = 1_000_000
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
    if min(h, w) <= 0 or step < row_bytes or step * h != memoryview(msg.data).nbytes:
        raise ValueError('image stride or buffer mismatch')
    shape = (h, w) if channels == 1 else (h, w, channels)
    strides = (step, dt.itemsize) if channels == 1 else (step, dt.itemsize * channels, dt.itemsize)
    return np.ndarray(shape, dtype=dt, buffer=msg.data, strides=strides)


def gray_image(msg):
    """Read actual pixel layout and normalize an image to uint8 gray."""
    if msg.encoding == 'mono8':
        return _pixels(msg, 'u1', 1)
    if msg.encoding not in GRAY:
        raise ValueError('expected rectified mono8, RGB(A)8 or BGR(A)8')
    channels = 4 if 'a' in msg.encoding else 3
    return cv.cvtColor(_pixels(msg, 'u1', channels), GRAY[msg.encoding])


def axial_depth(msg, units):
    """Convert confirmed axial depth exactly once."""
    if msg.encoding == '32FC1' and units == 'axial_m':
        return _pixels(msg, 'f4', 1).astype(np.float32, copy=False)
    if msg.encoding == '16UC1' and units == 'axial_mm':
        return _pixels(msg, 'u2', 1).astype(np.float32) / np.float32(1000.0)
    raise ValueError('depth encoding disagrees with declared axial units')


def rectified_camera(info):
    """Use the left rectified projection at the registered resolution."""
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


def run_spec(profile):
    """Extract a single-run profile and require explicit clock and data qualification."""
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


class Pairer:
    """Align a single synchronized rectified camera stream. Reset only with a new run."""

    def __init__(self, frame, counts=None):
        self.frame = frame
        self.counts = Counter() if counts is None else counts
        self.queues = {k: deque() for k in TYPES}
        self.last = {k: 0 for k in TYPES}

    def push(self, key, receipt, msg):
        """Return aligned one-use triples in order. Hold at most six messages per topic."""
        queues, counts, last = self.queues, self.counts, self.last
        t = _stamp(msg)
        if t <= last[key]:
            raise ValueError('missing, repeated or reversed capture stamp on ' + key)
        if msg.header.frame_id != self.frame:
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
