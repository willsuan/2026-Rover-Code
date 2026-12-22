"""Read a short, stationary ROS 2 sensor recording into an offline replay run.

No node, discovery, bag playback or use of robot middleware. Only the three
explicitly named topics are deserialized. Inputs must be trusted local files.
"""

import argparse
from collections import Counter
from dataclasses import asdict
import json
from pathlib import Path
from tempfile import TemporaryDirectory

import numpy as np
from rosbags.rosbag2 import Reader
from rosbags.typesys import Stores, get_typestore

from perception.post_frames import (
    Pairer, TYPES, axial_depth, gray_image, rectified_camera, run_spec,
)
from post_replay import Replay


def _triples(messages, profile, counts):
    """Expose the same alignment as the subscriber and account for leftovers."""
    pairer = Pairer(profile['frame'], counts)
    for key, receipt, msg in messages:
        yield from pairer.push(key, receipt, msg)
    for k, q in pairer.queues.items():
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
    spec = run_spec(profile)
    counts = Counter()
    camera = None
    modes = None
    for group in _triples(source, profile, counts):
        image_t, _, image = group['image']
        depth_t, _, depth = group['depth']
        _, _, info = group['info']
        now = max(t for _, t, _ in group.values())
        current = rectified_camera(info)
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
        np.savez(folder / name, gray=gray_image(image),
                 z_m=axial_depth(depth, profile['depth_units']))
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
