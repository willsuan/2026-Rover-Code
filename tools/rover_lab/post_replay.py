"""Replay rectified ZED-style data locally. No ROS graph, command output or device I/O."""

import argparse
from collections import deque
from dataclasses import asdict
import json
from math import dist, hypot, isfinite
from pathlib import Path
import sys
from zipfile import BadZipFile

import numpy as np
from perception.post_observation import Camera, Rejected, observe_post

MS = 1_000_000
TARGET_TTL = 200 * MS
WITNESS_TTL = 100 * MS
HISTORY = 3


def _integer(x):
    return type(x) is int and 0 <= x < 2**63


def _positive(x):
    return type(x) in (int, float) and isfinite(x) and x > 0


def _require(ok, reason):
    if not ok:
        raise Rejected(reason)


def _load_pair(folder, name):
    path = (folder / name).resolve()
    if path.parent != folder or path.suffix != '.npz' or name != path.name:
        raise ValueError('expected a local .npz filename')
    with np.load(path, allow_pickle=False) as pair:
        return pair['gray'], pair['z_m']


def _fixture(spec):
    """Read an optional synthetic body model. Real captures have no arrival status."""
    if 'fixture' not in spec:
        return None
    cfg = spec['fixture']
    if cfg['kind'] != 'synthetic_stationary' or spec['serial'] != 'simulated_camera':
        raise ValueError('fixture scoring requires simulated input')
    for key in ('half_length_m', 'half_width_m', 'distance_bound_m', 'min_gap_m'):
        if not _positive(cfg[key]):
            raise ValueError('invalid fixture dimension')
    if cfg['min_gap_m'] >= 1:
        raise ValueError('invalid fixture band')
    transform = np.asarray(cfg['base_from_optical'], dtype=float)
    if transform.shape != (3, 4) or not np.isfinite(transform).all():
        raise ValueError('expected a finite 3 by 4 transform')
    r = transform[:, :3]
    if not (np.allclose(r.T @ r, np.eye(3), atol=1e-6, rtol=0) and np.linalg.det(r) > 0):
        raise ValueError('invalid rotation')
    return cfg, transform


class Replay:
    """Bind measurements to one run, calibration, sensor clock and target identity."""

    def __init__(self, spec):
        if spec['format'] != 'rectified-axial-metres-v1':
            raise ValueError('unknown format')
        for k in ('run', 'serial', 'calibration', 'frame'):
            if not isinstance(spec[k], str) or not spec[k].strip():
                raise ValueError('missing identity')
        if not _integer(spec['epoch']) or spec['epoch'] == 0:
            raise ValueError('uninitialized clock epoch')
        if not _integer(spec['marker_id']) or spec['marker_id'] >= 50:
            raise ValueError('invalid marker ID')
        if not _positive(spec['edge_m']):
            raise ValueError('invalid marker edge')
        self.camera = Camera(*(spec[k] for k in ('width', 'height', 'fx', 'fy', 'cx', 'cy')))
        self.spec = spec
        self.fixture = _fixture(spec)
        self.history = deque(maxlen=HISTORY)
        self.last_use = -1
        self.last_image = -1
        self.last_depth = -1
        self.blocked = False

    def _check_pair(self, row):
        for k in ('image_ns', 'depth_ns', 'use_ns', 'clock_bound_ns'):
            _require(_integer(row[k]), 'clock_format')
        now, image, depth = row['use_ns'], row['image_ns'], row['depth_ns']
        if now < self.last_use:
            self.blocked = True
        _require(not self.blocked, 'clock_reset')
        self.last_use = now
        _require(_integer(row['epoch']) and row['epoch'] == self.spec['epoch'], 'epoch')
        for key in ('frame', 'calibration'):
            _require(row[key] == self.spec[key], key)
        bound = row['clock_bound_ns']
        _require(bound <= 2 * MS, 'clock_uncertainty')
        _require(min(image, depth) > 0, 'unset_stamp')
        _require(max(image, depth) <= now, 'future')
        _require(image > self.last_image and depth > self.last_depth, 'repeated_or_reordered')
        self.last_image, self.last_depth = image, depth
        _require(abs(image - depth) <= 10 * MS, 'pair_skew')
        oldest = min(image, depth) - bound
        _require(now - oldest < TARGET_TTL, 'expired')
        return oldest

    def _check_fixture(self, row, estimate, oldest, result):
        cfg, transform = self.fixture
        now = row['use_ns']
        _require(row.get('pose_bounded') is True, 'pose_unbounded')
        for name in ('stopped', 'coverage'):
            t = row.get(name + '_ns')
            _require(row.get(name) is True and _integer(t) and 0 < t <= now, name)
            _require(now - t + row['clock_bound_ns'] < WITNESS_TTL, name)
        xyz = (transform @ np.r_[estimate.optical_m, 1.0]).tolist()
        # Distance to a *visible point* on the fixture, never subtract post radius.
        gap = hypot(max(abs(xyz[0]) - cfg['half_length_m'], 0),
                    max(abs(xyz[1]) - cfg['half_width_m'], 0))
        low, high = gap - cfg['distance_bound_m'], gap + cfg['distance_bound_m']
        result.update(base_m=xyz, point_gap_m=gap, interval_m=[low, high])
        _require(cfg['min_gap_m'] <= low and high <= 1.0, 'outside_band')
        # Coverage and rest are rechecked on each observation. Older targets must
        # *still* be fresh at the current decision, including clock uncertainty.
        while any(expiry <= now for expiry, _, _ in self.history):
            self.history.popleft()
        if self.history and now - self.history[-1][1] >= WITNESS_TTL:
            self.history.clear()
        self.history.append((oldest + TARGET_TTL, now, xyz))
        for _, _, p in self.history:
            _require(dist(p, xyz) <= 0.04, 'position_jump')
        return 'FIXTURE_MATCH' if len(self.history) == HISTORY else 'COLLECTING'

    def step(self, row, load):
        """Emit one receipt. A rejected observation always clears the match history."""
        result = dict(run=self.spec['run'], sample=row['sample'], frame=self.spec['frame'],
                      calibration=self.spec['calibration'], marker_id=self.spec['marker_id'],
                      epoch=self.spec['epoch'], image_ns=row['image_ns'], use_ns=row['use_ns'],
                      depth_ns=row['depth_ns'], source_frame=row['frame'],
                      source_epoch=row['epoch'], source_calibration=row['calibration'])
        try:
            oldest = self._check_pair(row)
            result['age_upper_ms'] = (row['use_ns'] - oldest) / MS
            gray, depth = load()
            obs = observe_post(gray, depth, self.camera, self.spec['marker_id'],
                               self.spec['edge_m'])
            result.update(asdict(obs))
            result['status'] = ('OBSERVED' if self.fixture is None else
                                self._check_fixture(row, obs, oldest, result))
        except Rejected as exc:
            self.history.clear()
            result.update(status='REFUSED', reason=str(exc))
        result['window'] = len(self.history)
        return result


def _unique(items):
    obj = dict(items)
    if len(obj) != len(items):
        raise ValueError('duplicate JSON key')
    return obj


def replay(folder):
    """Read one immutable directory. Survey labels are intentionally never loaded."""
    root = Path(folder).resolve()
    spec = json.loads((root / 'run.json').read_text(encoding='utf-8'), object_pairs_hook=_unique)
    state = Replay(spec)
    seen = set()
    files = set()
    rows = spec['observations']
    if not isinstance(rows, list) or not rows:
        raise ValueError('expected at least one observation')
    receipts = []
    for row in rows:
        sample = row['sample']
        if not isinstance(sample, str) or not sample.strip() or sample in seen:
            raise ValueError('invalid or repeated sample ID')
        seen.add(sample)
        if row['file'] in files:
            raise ValueError('reused frame file')
        files.add(row['file'])
        receipts.append(state.step(row, lambda: _load_pair(root, row['file'])))
    return receipts


def main(argv=None):
    """Send newline-delimited receipts to stdout only after parsing the full run."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('directory', type=Path)
    args = parser.parse_args(argv)
    try:
        lines = [json.dumps(r, sort_keys=True, allow_nan=False) for r in replay(args.directory)]
    except (KeyError, TypeError, ValueError, OSError, BadZipFile, EOFError, OverflowError) as exc:
        print('Invalid replay:', exc, file=sys.stderr)
        return 2
    for line in lines:
        print(line)
    return 0


if __name__ == '__main__':
    raise SystemExit(main())
