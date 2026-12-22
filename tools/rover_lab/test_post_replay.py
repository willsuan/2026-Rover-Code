"""End-to-end post replay, temporal invariants and rejection tests."""

import io
import json
from contextlib import redirect_stderr, redirect_stdout
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest

import numpy as np

from benchmark_post import CAMERA, case
from make_post_fixture import config, frame, generate, render
from post_replay import MS, Replay, main, replay
from perception.post_observation import Camera, Rejected, observe_post


class ObservationTests(unittest.TestCase):
    def setUp(self):
        self.camera = Camera(640, 480, 560, 560, 319.5, 239.5)
        self.gray, self.z = render(17)

    def test_project_center(self):
        p = observe_post(self.gray, self.z, self.camera, 1, 0.15)
        self.assertLess(np.linalg.norm(np.array(p.optical_m) - [0, 0, 1.3125]), 0.005)
        self.assertLess(p.rms_px, 1.0)

    def test_axes(self):
        gray, z = render(4, shift=(64, -40))
        xyz = observe_post(gray, z, self.camera, 1, 0.15).optical_m
        self.assertAlmostEqual(xyz[0], 0.15, delta=0.005)
        self.assertLess(xyz[1], 0)

    def test_wrong_tag_and_scale(self):
        for marker, edge, reason in ((2, 0.15, 'wrong_marker'), (1, 0.20, 'range_disagreement')):
            with self.assertRaisesRegex(Rejected, reason):
                observe_post(self.gray, self.z, self.camera, marker, edge)

    def test_more_than_one_tag_is_ambiguous(self):
        gray, _ = render(7, marker_id=3, shift=(120, 0))
        with self.assertRaisesRegex(Rejected, 'multiple_markers'):
            observe_post(np.minimum(gray, self.gray), self.z, self.camera, 1, 0.15)

    def test_oblique_small_markers(self):
        for key in (312274, 314969, 311405, 314837):
            gray, depth, truth = case('far', key)
            candidate = observe_post(gray, depth, CAMERA, 1, 0.15)
            self.assertLess(abs(candidate.pnp_z_m - truth[2]), 0.08)
            self.assertLess(np.linalg.norm(candidate.optical_m - truth), 0.10)

    def test_small_marker_cannot_hide_quarter_metre_depth_offset(self):
        # Both builds decode these four clean far views. Ensure the extra
        # quarter metre is rejected specifically by the range cross-check.
        for key in (312274, 314969, 311405, 314837):
            gray, depth, _ = case('far', key)
            observe_post(gray, depth, CAMERA, 1, 0.15)
            with self.assertRaisesRegex(Rejected, '^range_disagreement$'):
                observe_post(gray, depth + 0.25, CAMERA, 1, 0.15)

        # A borderline sample is decodable on OpenCV 4.11 but can be
        # undecodable on 5.0. It must never produce an accepted observation.
        gray, depth, _ = case('far_bad_depth', 312437)
        with self.assertRaisesRegex(Rejected, '^(range_disagreement|no_marker)$'):
            observe_post(gray, depth, CAMERA, 1, 0.15)

    def test_near_scale_error_below_absolute_limit(self):
        for scale in (0.96, 1.04):
            with self.subTest(scale=scale), self.assertRaisesRegex(Rejected, 'range_disagreement'):
                observe_post(self.gray, self.z * scale, self.camera, 1, 0.15)

    def test_partial_shadow_and_unmodified_input(self):
        v, u = np.indices(self.gray.shape)
        shade = 0.39 + 0.61 * np.clip(0.5 + ((u-320) + 0.42*(v-240))/4., 0, 1)
        image = ((23 + self.gray * 0.81) * shade).astype(np.uint8)
        before = image.copy()
        point = observe_post(image, self.z, self.camera, 1, 0.15).optical_m
        self.assertLess(np.linalg.norm(np.array(point) - [0, 0, 1.3125]), 0.005)
        self.assertTrue(np.array_equal(before, image))

    def test_depth_quality(self):
        for bad in (0, -1, np.nan, np.inf):
            with self.assertRaisesRegex(Rejected, 'sparse_depth'):
                observe_post(self.gray, np.full_like(self.z, bad), self.camera, 1, 0.15)
        self.z[:, ::2] += 0.2
        with self.assertRaisesRegex(Rejected, 'mixed_depth'):
            observe_post(self.gray, self.z, self.camera, 1, 0.15)

    def test_format_and_calibration(self):
        for gray, z in [(self.gray[:20], self.z), (self.gray, self.z[:20]),
                        (self.gray, np.zeros_like(self.gray, dtype=np.uint16))]:
            with self.assertRaises(Rejected):
                observe_post(gray, z, self.camera, 1, 0.15)
        for fx in (0, -2, True, np.nan):
            with self.assertRaises(ValueError):
                Camera(640, 480, fx, 560, 319.5, 239.5)
        for marker, size in ((50, 0.15), (-1, 0.15), (True, 0.15), (1, np.nan)):
            with self.assertRaises(ValueError):
                observe_post(self.gray, self.z, self.camera, marker, size)


class ReplayTests(unittest.TestCase):
    def test_generated_run(self):
        with TemporaryDirectory() as tmp:
            folder = Path(tmp) / 'fixture'
            generate(folder)
            rows = replay(folder)
            self.assertEqual(rows, replay(folder))
            self.assertEqual([r['sample'] for r in rows if r['status'] == 'FIXTURE_MATCH'],
                             ['frame_002', 'frame_014'])
            reasons = ['wrong_marker', 'no_marker', 'sparse_depth', 'pair_skew',
                       'range_disagreement', 'coverage', 'stopped', 'outside_band', 'calibration']
            self.assertEqual([r['reason'] for r in rows if r['status'] == 'REFUSED'], reasons)
            self.assertAlmostEqual(rows[2]['point_gap_m'], 0.8625, delta=0.005)
            self.assertEqual(rows[12]['window'], 1)
            with self.assertRaises(FileExistsError):
                generate(folder)

    def test_real_recordings_are_observation_only(self):
        cfg = config()
        cfg['serial'] = 'real'
        with self.assertRaises(ValueError):
            Replay(cfg)
        del cfg['fixture']
        state = Replay(cfg)
        for i in range(4):
            self.assertEqual(state.step(frame(i), lambda: render(0))['status'], 'OBSERVED')

    def test_invalid_rotation(self):
        for value in (0, -1, float('nan')):
            cfg = config()
            cfg['fixture']['base_from_optical'][0][2] = value
            with self.assertRaises(ValueError):
                Replay(cfg)

    def test_time_and_identity_checked_before_loading(self):
        for change, reason in [
            ({'epoch': 0}, 'epoch'), ({'epoch': True}, 'epoch'), ({'frame': 'base_link'}, 'frame'),
            ({'calibration': 'other'}, 'calibration'), ({'depth_ns': 1010 * MS + 1}, 'pair_skew'),
            ({'clock_bound_ns': 2 * MS + 1}, 'clock_uncertainty'),
            ({'use_ns': 1199 * MS}, 'expired'), ({'depth_ns': 0}, 'unset_stamp'),
            ({'image_ns': 1050 * MS}, 'future'), ({'image_ns': -1}, 'clock_format'),
        ]:
            with self.subTest(change=change):
                r = Replay(config()).step({**frame(0), **change}, lambda: self.fail('loaded data'))
                self.assertEqual(r['reason'], reason)

    def test_target_and_witness_expire_separately(self):
        for age, status in ((45, 'FIXTURE_MATCH'), (65, 'COLLECTING')):
            state = Replay(config())
            for i in range(3):
                row = frame(i)
                row['use_ns'] = row['image_ns'] + age * MS
                r = state.step(row, lambda: render(0))
            self.assertEqual(r['status'], status)
        for key in ('stopped', 'coverage'):
            row = frame(0)
            row[key + '_ns'] = row['use_ns'] - 99 * MS
            self.assertEqual(Replay(config()).step(row, lambda: render(0))['reason'], key)

    def test_reordered_or_duplicate_data(self):
        state = Replay(config())
        state.step(frame(0), lambda: render(0))
        duplicate = dict(frame(0), image_ns=1003 * MS)
        result = state.step(duplicate, lambda: render(0))
        self.assertEqual(result['reason'], 'repeated_or_reordered')
        earlier = dict(frame(0), use_ns=1044 * MS)
        self.assertEqual(state.step(earlier, lambda: render(0))['reason'], 'clock_reset')
        self.assertEqual(state.step(frame(2), lambda: render(0))['reason'], 'clock_reset')

    def test_different_points_at_same_distance_do_not_match(self):
        state = Replay(config())
        state.step(frame(0), lambda: render(0))
        result = state.step(frame(1), lambda: render(1, shift=(36, 0)))
        self.assertEqual(result['reason'], 'position_jump')
        self.assertEqual(result['window'], 0)

    def test_gap_and_lost_witness_clear_history(self):
        state = Replay(config())
        for i in (0, 1, 5):
            row = state.step(frame(i), lambda: render(0))
        self.assertEqual(row['window'], 1)
        for key in ('stopped', 'coverage', 'pose_bounded'):
            row = state.step(dict(frame(6), **{key:False}), lambda: render(1))
            self.assertEqual(row['window'], 0)
            state = Replay(config())

    def test_malformed_manifest_cannot_leave_partial_output(self):
        with TemporaryDirectory() as tmp:
            root = Path(tmp) / 'fixture'
            generate(root)
            manifest = root / 'run.json'
            spec = json.loads(manifest.read_text())
            for field, value in [('sample', 'frame_000'), ('file', '../example.npz'),
                                 ('file', 'frame_000.npz'), ('file', '/tmp/bad.npz')]:
                cfg = json.loads(json.dumps(spec))
                cfg['observations'][1][field] = value
                manifest.write_text(json.dumps(cfg))
                with redirect_stdout(io.StringIO()) as output, redirect_stderr(io.StringIO()):
                    self.assertEqual(main([str(root)]), 2)
                    self.assertEqual(output.getvalue(), '')


if __name__ == '__main__':
    unittest.main()
