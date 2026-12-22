"""Create a reproducible, motionless RGB-D example for post_replay.py."""

import argparse
import json
from pathlib import Path

import cv2 as cv
import numpy as np

from post_replay import MS


def config():
    """Use intentionally artificial dimensions and pinhole intrinsics."""
    return {
        'format': 'rectified-axial-metres-v1',
        'run': 'synthetic_post',
        'serial': 'simulated_camera',
        'calibration': 'fixture_v1',
        'frame': 'left_optical',
        'epoch': 1,
        'width': 640,
        'height': 480,
        'fx': 560.0,
        'fy': 560.0,
        'cx': 319.5,
        'cy': 239.5,
        'edge_m': 0.15,
        'marker_id': 1,
        'fixture': {
            'kind': 'synthetic_stationary',
            'half_length_m': 0.55,
            'half_width_m': 0.42,
            'distance_bound_m': 0.055,
            'min_gap_m': 0.35,
            'base_from_optical': [[0, 0, 1, 0.1], [-1, 0, 0, 0], [0, -1, 0, 0.7]],
        },
        'observations': [],
    }


def frame(index, period_ms=67):
    """Generate timestamps in one clock domain at approximately 15 Hz."""
    t = (1000 + index * period_ms) * MS
    return dict(sample=f'frame_{index:03d}', file=f'frame_{index:03d}.npz',
                frame='left_optical', calibration='fixture_v1', epoch=1, image_ns=t,
                depth_ns=t + 2 * MS, use_ns=t + 45 * MS, clock_bound_ns=MS,
                stopped=True, stopped_ns=t + 35 * MS, pose_bounded=True,
                coverage=True, coverage_ns=t + 40 * MS)


def render(index, marker_id=1, side=64, shift=(0, 0)):
    """Render the black square and the corresponding fronto-parallel depth."""
    dictionary = cv.aruco.getPredefinedDictionary(cv.aruco.DICT_4X4_50)
    gray = np.full((480, 640), 255, np.uint8)
    depth = np.full(gray.shape, np.nan, np.float32)
    if marker_id is not None:
        if hasattr(cv.aruco, 'generateImageMarker'):
            tag = cv.aruco.generateImageMarker(dictionary, marker_id, side)
        else:
            tag = cv.aruco.drawMarker(dictionary, marker_id, side)
        y, x = 240 - side // 2 + shift[1], 320 - side // 2 + shift[0]
        gray[y:y + side, x:x + side] = tag
        rng = np.random.default_rng(index)
        z = 0.15 * 560.0 / side
        depth[y:y + side, x:x + side] = z + rng.normal(0, 0.002, size=(side, side))
    return gray, depth


def generate(path):
    """Write a new fixture directory without overwriting earlier inputs."""
    path = Path(path)
    path.mkdir(parents=True, exist_ok=False)
    spec = config()
    for i in range(15):
        row = frame(i)
        gray, depth = render(i)
        if i == 3:
            gray, depth = render(i, marker_id=2)
        elif i == 4:
            gray, depth = render(i, marker_id=None)
        elif i == 5:
            depth.fill(np.nan)
        elif i == 6:
            row['depth_ns'] += 10 * MS
        elif i == 7:
            depth += 0.5
        elif i == 8:
            row['coverage'] = False
        elif i == 9:
            row['stopped'] = False
        elif i == 10:
            gray, depth = render(i, side=42)
        elif i == 11:
            row['calibration'] = 'retired'
        np.savez_compressed(path / row['file'], gray=gray, z_m=depth)
        spec['observations'].append(row)
    (path / 'run.json').write_text(json.dumps(spec, indent=2) + '\n', encoding='utf-8')


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('directory', type=Path)
    generate(parser.parse_args().directory)
