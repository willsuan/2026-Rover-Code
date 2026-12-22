"""Check the pinned ONNX decoder on the laptop without ROS or a camera."""

from pathlib import Path
import tempfile
import unittest

import cv2 as cv
import numpy as np

from perception.hammer_onnx import HammerOnnx, ImageMap, letterbox, decode


MODEL = (Path(__file__).resolve().parents[2] / 'ros2_ws/src/perception/perception'
         / 'models/hammer/best.onnx')


def silhouette():
    """A deliberately selected shape that exercises a nonempty network output."""
    frame = np.full((160, 224, 3), (142, 147, 155), np.uint8)
    cv.rectangle(frame, (109, 45), (115, 134), (122, 135, 143), -1)
    cv.rectangle(frame, (105, 77), (119, 142), (24, 84, 215), -1)
    cv.rectangle(frame, (105, 135), (119, 142), (14, 50, 129), -1)
    head = np.array([[82, 43], [82, 29], [127, 34], [151, 55], [127, 43]], np.int32)
    cv.fillConvexPoly(frame, head, (78, 81, 82))
    transform = cv.getRotationMatrix2D((112, 80), 60, .65)
    return cv.warpAffine(frame, transform, (224, 160), borderMode=cv.BORDER_REPLICATE)


class Geometry(unittest.TestCase):
    def setUp(self):
        self.raw = np.zeros((1, 5, 8400), np.float32)
        self.mapping = ImageMap(1280, 720, 640, 360, 0, 140)

    def test_rgb_and_letterbox(self):
        data = np.full((720, 1280, 3), (17, 51, 255), np.uint8)
        blob, mapping = letterbox(data)
        self.assertEqual(mapping, self.mapping)
        self.assertEqual(blob.shape, (1, 3, 640, 640))
        np.testing.assert_allclose(blob[0, :, 139, 0], 114/255, atol=1e-6)
        np.testing.assert_allclose(blob[0, :, 140, 0], [1., .2, 17/255], atol=1e-6)

    def test_odd_horizontal_padding_roundtrip(self):
        _, t = letterbox(np.zeros((359, 199, 3), np.uint8))
        self.assertEqual(t, ImageMap(199, 359, 355, 640, 142, 0))
        self.raw[0, :, 0] = [319.5, 320, 355, 640, .9]
        np.testing.assert_allclose(decode(self.raw, t, .1).boxes[0].xyxy[0],
                                   (0., 0., 199., 359.), atol=1e-9, rtol=0)

    def test_rescale_nms_and_threshold(self):
        self.raw[0, :, 0] = [70, 180, 100, 40, .51]
        self.raw[0, :, 1] = [70, 180, 100, 40, .92]
        self.raw[0, :, 2] = [450, 440, 80, 80, .5]
        boxes = decode(self.raw, self.mapping, .5).boxes
        self.assertEqual(len(boxes), 1)
        self.assertAlmostEqual(boxes[0].conf[0], .92, places=5)
        self.assertEqual(boxes[0].xyxy[0], (40., 40., 240., 120.))

    def test_padding_is_not_an_object(self):
        self.raw[0, :, 0] = [10, 10, 10, 10, .88]
        self.assertEqual(decode(self.raw, self.mapping, .5).boxes, [])
        self.raw[0, :, 1] = [10, 140, 50, 50, .85]
        self.assertEqual(decode(self.raw, self.mapping, .5).boxes[0].xyxy[0],
                         (0., 0., 70., 50.))

    def test_bad_tensor(self):
        for bad in (self.raw[:, :4], self.raw.astype(np.float64), self.raw.transpose(0, 2, 1)):
            with self.assertRaises(ValueError):
                decode(bad, self.mapping, .5)
        for row in ([1, 1, 1, 1, np.nan], [1, 1, -9, 7, .8], [1, 1, 1, 1, 4]):
            self.raw[0, :, 0] = row
            with self.assertRaises(ValueError):
                decode(self.raw, self.mapping, .5)

    def test_bad_image(self):
        for frame in (np.zeros((1, 2)), np.zeros((0, 2, 3), np.uint8),
                      np.zeros((10, 8, 4), np.uint8)):
            with self.assertRaises(ValueError):
                letterbox(frame)

    def test_nonmatching_export(self):
        with tempfile.TemporaryDirectory() as root:
            path = Path(root) / 'other.onnx'
            path.write_bytes(b'fixture')
            with self.assertRaisesRegex(ValueError, 'unreviewed'):
                HammerOnnx(path)


class PinnedNetwork(unittest.TestCase):
    def test_real_weights(self):
        net = HammerOnnx(MODEL)
        blank = np.full((640, 640, 3), 114, np.uint8)
        self.assertEqual(net(blank, imgsz=640, conf=.5)[0].boxes, [])
        fixture = silhouette()
        active = net(fixture, imgsz=640, conf=.5)[0].boxes
        self.assertGreater(len(active), 0)
        self.assertEqual(active[0].cls, (0,))
        np.testing.assert_allclose(active[0].xyxy[0], [106.4, 73.3, 151.2, 106.1], atol=1.)
        self.assertAlmostEqual(active[0].conf[0], .851, delta=.02)


if __name__ == '__main__':
    unittest.main()
