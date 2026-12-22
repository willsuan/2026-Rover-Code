"""Deterministic stress test for the stationary post observer, without ROS.

Time the observer on pre-rendered inputs. Timings exclude generation, I/O and
transport. Image families are synthetic and make no statements about field rate.
"""

import argparse
from collections import Counter
import json
from math import dist
from time import perf_counter_ns

import cv2 as cv
import numpy as np

from perception.post_observation import Camera, Rejected, observe_post

CAMERA = Camera(1280, 720, 700, 700, 639.5, 359.5)
POSITIVE = ('near', 'far', 'degraded')
NEGATIVE = ('wrong_id', 'empty', 'wrong_size', 'bad_depth', 'mixed_depth', 'no_depth',
            'extra_id', 'far_bad_depth')
SRC = np.array([[-0.5, -0.5], [359.5, -0.5], [359.5, 359.5], [-0.5, 359.5]], np.float32)


def _marker(marker_id):
    dictionary = cv.aruco.getPredefinedDictionary(cv.aruco.DICT_4X4_50)
    if hasattr(cv.aruco, 'generateImageMarker'):
        return cv.aruco.generateImageMarker(dictionary, marker_id, 360)
    return cv.aruco.drawMarker(dictionary, marker_id, 360)


def case(kind, seed):
    """Render an oblique square with perspective, subpixel sampling and axial depth."""
    rng = np.random.default_rng(seed)
    k = CAMERA.matrix()
    h, w = CAMERA.height, CAMERA.width
    z = rng.uniform(3.0, 5.0) if kind.startswith('far') else rng.uniform(1.5, 3.0)
    truth = np.array([rng.uniform(-0.58, 0.58) * z, rng.uniform(-0.32, 0.32) * z, z])
    angles = np.radians(rng.uniform([-20, -40, -45], [20, 40, 45]))
    r = cv.Rodrigues(angles)[0] @ np.diag([1.0, -1.0, -1.0])
    edge = 0.20 if kind == 'wrong_size' else 0.15
    obj = np.array([[-1, 1, 0], [1, 1, 0], [1, -1, 0], [-1, -1, 0]]) * (edge / 2)
    corners = cv.projectPoints(obj, cv.Rodrigues(r)[0], truth, k, None)[0].reshape(4, 2)
    x, y, dx, dy = cv.boundingRect(corners.astype('float32'))
    x -= 24
    y -= 24
    dx += 48
    dy += 48
    if min(x, y) < 0 or x + dx >= w or y + dy >= h:
        raise ValueError('invalid generated crop')

    # Use supersampling in the local patch. The image searched is always full size.
    local = corners - [x, y]
    homography = cv.getPerspectiveTransform(SRC, ((local + 0.5) * 3 - 0.5).astype('float32'))
    marker_id = 3 if kind == 'wrong_id' else 1
    target = cv.warpPerspective(_marker(marker_id), homography, (dx * 3, dy * 3),
                                flags=cv.INTER_LINEAR, borderValue=255)
    patch = cv.resize(target, (dx, dy), interpolation=cv.INTER_AREA)
    degraded = kind == 'degraded'
    contrast = rng.uniform(0.38, 0.63) if degraded else rng.uniform(0.65, 0.90)
    patch = 238.0 - contrast * (255.0 - patch.astype(np.float32))
    sigma = rng.uniform(0.85, 1.35) if degraded else rng.uniform(0.32, 0.70)
    patch = cv.GaussianBlur(patch, (7, 7), sigma)
    patch += rng.normal(0, 9 if degraded else 3, patch.shape).astype(np.float32)
    background = rng.uniform(75, 165, (36, 64)).astype(np.uint8)
    gray = cv.resize(background, (w, h), interpolation=cv.INTER_LINEAR)
    for _ in range(32):
        p = tuple(rng.integers((0, 0), (w, h)))
        cv.circle(gray, p, int(rng.integers(3, 23)), int(rng.integers(10, 155)), -1)
    if kind != 'empty':
        gray[y:y + dy, x:x + dx] = np.clip(patch, 0, 255).astype(np.uint8)
    if kind == 'extra_id':
        gray[12:108, 12:108] = 255
        gray[36:84, 36:84] = cv.resize(_marker(4), (48, 48), interpolation=cv.INTER_AREA)

    depth = np.full((h, w), np.nan, np.float32)
    if kind not in ('empty', 'no_depth'):
        mask = np.zeros((dy, dx), np.uint8)
        cv.fillConvexPoly(mask, np.rint(local).astype(np.int32), 1)
        yy, xx = np.where(mask)
        rays = np.stack([(xx + x - CAMERA.cx) / CAMERA.fx, (yy + y - CAMERA.cy) / CAMERA.fy,
                         np.ones(len(xx))])
        normal = r[:, 2]
        axial = (normal @ truth) / np.einsum('i,ij->j', normal, rays)
        axial += rng.normal(0, 0.003 * z, len(xx))
        if kind in ('bad_depth', 'far_bad_depth'):
            axial += 0.25
        elif kind == 'mixed_depth':
            axial[::2] += 0.35
        else:
            axial[rng.random(len(xx)) < 0.04] = np.nan
        depth[y + yy, x + xx] = axial
    return gray, depth, truth


def benchmark(n, seed, observe=observe_post):
    """Interleave scene types and count errors, abstentions and timing tails."""
    cv.setNumThreads(1)
    rng = np.random.default_rng(seed)
    groups = POSITIVE + NEGATIVE
    cases = [(name, seed + i * len(groups) + j) for j, name in enumerate(groups)
             for i in range(n if name in POSITIVE else (n + 1) // 2)]
    rng.shuffle(cases)
    for i in range(8):
        gray, z, _ = case('near', seed + 1_000_000 + i)
        try:
            observe(gray, z, CAMERA, 1, 0.15)
        except Rejected:
            pass
    records = []
    for name, key in cases:
        gray, z, truth = case(name, key)
        point, reason = None, None
        start = perf_counter_ns()
        try:
            point = observe(gray, z, CAMERA, 1, 0.15).optical_m
        except Rejected as exc:
            reason = str(exc)
        elapsed = (perf_counter_ns() - start) / 1e6
        error = dist(truth, point) if point is not None and name in POSITIVE else None
        records.append((name, elapsed, reason, error))
    summary = {'opencv': cv.__version__, 'numpy': np.__version__, 'seed': seed,
               'attempts': len(records), 'requested_threads': 1,
               'reported_threads': cv.getNumThreads(), 'groups': {}}
    for name in groups:
        rows = [r for r in records if r[0] == name]
        errors = [r[3] for r in rows if r[3] is not None]
        summary['groups'][name] = {
            'total': len(rows), 'accepted': sum(r[2] is None for r in rows),
            'within_10cm': sum(err <= 0.10 for err in errors) if name in POSITIVE else None,
            'p95_error_m': float(np.quantile(errors, 0.95)) if errors else None,
            'reasons': dict(Counter(r[2] for r in rows if r[2] is not None)),
        }
    summary['false_accepted'] = sum(r[2] is None and r[0] in NEGATIVE for r in records)
    summary['observer_ms'] = dict(zip(('p50', 'p95', 'p99', 'worst'),
                                      np.quantile([r[1] for r in records],
                                                  [0.5, 0.95, 0.99, 1.0]).tolist()))
    return summary


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--count', type=int, default=100, help='cases per positive group')
    parser.add_argument('--seed', type=int, default=1701)
    args = parser.parse_args()
    if args.count < 1 or args.seed < 0:
        parser.error('count must be positive and seed nonnegative')
    print(json.dumps(benchmark(args.count, args.seed), indent=2))
