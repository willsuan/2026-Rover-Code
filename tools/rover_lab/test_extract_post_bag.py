"""Write real CDR fixtures to an isolated SQLite ROS 2 bag and read them back."""

from collections import Counter
import json
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest

import numpy as np
from rosbags.rosbag2 import Writer
from rosbags.typesys import Stores, get_typestore

from extract_post_bag import _triples, extract
from perception.post_frames import TYPES, axial_depth, gray_image, rectified_camera
from make_post_fixture import config, render
from post_replay import MS, replay

STORE = get_typestore(Stores.ROS2_HUMBLE)
MSG = STORE.types


def profile():
    cfg = config()
    for k in ('fixture', 'observations', 'format', 'width', 'height', 'fx', 'fy', 'cx', 'cy'):
        del cfg[k]
    cfg.update(same_clock=True, clock_bound_ns=MS, serial='bag_test',
               rectified_registered=True, depth_units='axial_m',
               topics={k: '/test/' + k for k in TYPES})
    return cfg


def header(stamp):
    t = MSG['builtin_interfaces/msg/Time'](*divmod(stamp, 1_000_000_000))
    return MSG['std_msgs/msg/Header'](t, 'left_optical')


def image(t, array, encoding, big=False, padding=0):
    data = array.astype(array.dtype.newbyteorder('>' if big else '<'))
    h, w = array.shape[:2]
    rows = data.view('u1').reshape(h, -1)
    padded = np.pad(rows, ((0, 0), (0, padding)), constant_values=119)
    return MSG[TYPES['image']](header(t), h, w, encoding, int(big),
                               padded.shape[1], padded.reshape(-1))


def info(t):
    p = np.array([[560., 0, 319.5, 0], [0, 560., 239.5, 0], [0, 0, 1, 0]])
    k = p[:, :3].copy()
    k[0, 0] = 700  # Raw fx differs from rectified fx.
    roi = MSG['sensor_msgs/msg/RegionOfInterest'](0, 0, 0, 0, False)
    return MSG[TYPES['info']](header(t), 480, 640, 'plumb_bob', np.zeros(5), k.ravel(),
                              np.eye(3).ravel(), p.ravel(), 0, 0, roi)


def write_bag(path, change_camera=False):
    with Writer(path, version=8) as writer:
        conns = {k: writer.add_connection('/test/' + k, v, typestore=STORE)
                 for k, v in TYPES.items()}
        for i in range(6):
            t = (2000 + i * 67) * MS
            gray, depth = render(i, 2 if i == 3 else 1)
            messages = dict(image=image(t, gray, 'mono8', padding=4), info=info(t),
                            depth=image(t + 2 * MS, depth, '32FC1', big=True, padding=8))
            if i == 1:
                del messages['depth']
            if change_camera and i == 5:
                messages['info'].p[0] += 5
            for j, (k, msg) in enumerate(messages.items()):
                data = STORE.serialize_cdr(msg, TYPES[k])
                writer.write(conns[k], t + (20 + j) * MS, data)


class BagTests(unittest.TestCase):
    def test_roundtrip(self):
        with TemporaryDirectory() as tmp:
            bag, out = Path(tmp) / 'source', Path(tmp) / 'paired'
            write_bag(bag)
            stats = extract(bag, profile(), out)
            self.assertEqual(stats['pairs'], 5)
            self.assertEqual(stats['unmatched_image'], 1)
            self.assertEqual(stats['unmatched_info'], 1)
            manifest = json.loads((out / 'run.json').read_text())
            self.assertNotIn('fixture', manifest)
            self.assertEqual(manifest['fx'], 560)
            results = replay(out)
            self.assertEqual([r.get('reason', r['status']) for r in results],
                             ['OBSERVED', 'OBSERVED', 'wrong_marker', 'OBSERVED', 'OBSERVED'])
            self.assertAlmostEqual(results[0]['optical_m'][2], 1.3125, delta=0.003)
            self.assertEqual(results[0]['age_upper_ms'], 23)
            with self.assertRaises(FileExistsError):
                extract(bag, profile(), out)
            with self.assertRaises(ValueError):
                extract(bag, profile(), bag / 'subdir')

    def test_limit_and_failed_calibration_change(self):
        with TemporaryDirectory() as tmp:
            bag, out = Path(tmp) / 'source', Path(tmp) / 'paired'
            write_bag(bag, change_camera=True)
            with self.assertRaisesRegex(ValueError, 'calibration or encoding changed'):
                extract(bag, profile(), out)
            self.assertFalse(out.exists())
            self.assertEqual(extract(bag, profile(), out, limit=2)['limit_reached'], 1)
            self.assertEqual(len(replay(out)), 2)

    def test_unqualified_clock_or_frame(self):
        with TemporaryDirectory() as tmp:
            bag, out = Path(tmp) / 'source', Path(tmp) / 'paired'
            write_bag(bag)
            for change in (dict(clock_bound_ns=3 * MS), dict(same_clock=False),
                           dict(frame='base_link'), dict(rectified_registered=False)):
                with self.assertRaises(ValueError):
                    extract(bag, dict(profile(), **change), out)
                self.assertFalse(out.exists())

    def test_padding_units_endianness(self):
        expected = np.array([[0., 0.018, 3.0], [0.7, 0.01, 2.5]], np.float32)
        for big in (True, False):
            raw = image(100, np.rint(expected * 1000).astype(np.uint16), '16UC1', big, 7)
            np.testing.assert_allclose(axial_depth(raw, 'axial_mm'), expected)
            with self.assertRaises(ValueError):
                axial_depth(raw, 'axial_m')
            encoded = image(100, expected, '32FC1', big, 1)
            np.testing.assert_array_equal(axial_depth(encoded, 'axial_m'), expected)
        encoded.step = 1
        with self.assertRaises(ValueError):
            axial_depth(encoded, 'axial_m')

    def test_channel_order(self):
        data = np.array([[[255, 0, 0], [0, 255, 0]]], np.uint8)
        self.assertEqual(gray_image(image(10, data, 'rgb8', padding=4)).tolist(), [[76, 150]])
        self.assertEqual(gray_image(image(10, data, 'bgr8', padding=4)).tolist(), [[29, 150]])

    def test_projection_change_and_binning(self):
        for attribute in ('binning_x', 'binning_y'):
            raw = info(100)
            setattr(raw, attribute, 2)
            with self.assertRaises(ValueError):
                rectified_camera(raw)
        raw = info(100)
        raw.p[3] = 2
        with self.assertRaises(ValueError):
            rectified_camera(raw)

    def test_bound_queue_and_refuse_time_reversal(self):
        source = [('info', t, info(t)) for t in range(1, 12)]
        counts = Counter()
        self.assertEqual(list(_triples(source, profile(), counts)), [])
        self.assertEqual(counts['overflow_info'], 5)
        self.assertEqual(counts['unmatched_info'], 6)
        with self.assertRaises(ValueError):
            list(_triples(source + source[:1], profile(), Counter()))


if __name__ == '__main__':
    unittest.main()
