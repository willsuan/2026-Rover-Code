"""
Local-only ROS adapter for one stationary practice marker.

An observation describes a point in the left optical frame. No navigation
goals, velocity commands or transforms are published by this node.
"""

import json
import math
import os
from pathlib import Path

from rclpy.node import Node
from rclpy.qos import qos_profile_sensor_data
from rover_interfaces.msg import Observation
from sensor_msgs.msg import CameraInfo, Image
import rclpy

from .post_frames import MS, Pairer, axial_depth, gray_image, rectified_camera, run_spec
from .post_observation import Camera, Rejected, observe_post

LIFETIME = 200 * MS


def validate(profile):
    """Bind one sensor and expected rectified projection to a replay session."""
    spec = run_spec(profile)
    for key in ('run', 'frame', 'serial', 'calibration', 'role'):
        if not isinstance(profile[key], str) or not profile[key].strip():
            raise ValueError('missing identity ' + key)
    if type(spec['epoch']) is not int or not 0 < spec['epoch'] < 2**64:
        raise ValueError('invalid epoch')
    if type(spec['marker_id']) is not int or not 0 <= spec['marker_id'] < 50:
        raise ValueError('invalid marker')
    for key in ('edge_m', 'xyz_sigma_m', 'min_z_m', 'max_z_m'):
        n = profile[key]
        if type(n) not in (int, float) or not math.isfinite(n) or not 0 < n <= 100:
            raise ValueError('missing or invalid ' + key)
    if profile['min_z_m'] >= profile['max_z_m']:
        raise ValueError('empty depth envelope')
    if profile['depth_units'] not in ('axial_m', 'axial_mm'):
        raise ValueError('unsupported depth units')
    return Camera(**profile['camera'])


class PostNode(Node):
    """Convert synchronized camera triples to typed, expiring optical positions."""

    def __init__(self, **kwargs):
        if os.environ.get('ROS_LOCALHOST_ONLY') != '1':
            raise RuntimeError('this replay adapter requires ROS_LOCALHOST_ONLY=1')
        super().__init__('stationary_post_observer', **kwargs)
        path = self.declare_parameter('profile_path', '').value
        if not path:
            raise ValueError('set profile_path to the qualified local replay profile')
        self.profile = json.loads(Path(path).read_text(encoding='utf-8'))
        self.camera = validate(self.profile)
        self.pairer = Pairer(self.profile['frame'])
        self.sequence = 0
        self.last_clock = -1
        self.blocked = False
        self.modes = None
        self.output = self.create_publisher(Observation, 'perception/observations', 1)
        for key in ('image', 'depth', 'info'):
            self.create_subscription(
                CameraInfo if key == 'info' else Image, self.profile['topics'][key],
                lambda msg, k=key: self.receive(k, msg), qos_profile_sensor_data)

    def _time(self):
        now = self.get_clock().now().nanoseconds
        if now < self.last_clock:
            raise ValueError('clock reset')
        self.last_clock = now
        return now

    def _result(self, header):
        self.sequence += 1
        result = Observation()
        result.header = header
        result.run_id = self.profile['run']
        result.sensor_id = self.profile['serial']
        result.clock_epoch = self.profile['epoch']
        result.sequence = self.sequence
        result.observation_id = (
            f'{result.run_id}/{result.sensor_id}/{result.clock_epoch}/{self.sequence}')
        result.calibration_id = self.profile['calibration']
        result.model_id = 'aruco_4x4_50_edge_v1'
        result.role = self.profile['role']
        result.track_id = f"marker_{self.profile['marker_id']}"
        result.clock_uncertainty_ns = self.profile['clock_bound_ns']
        return result

    def receive(self, key, msg):
        """Latch a corrupt run until a new session is started."""
        if self.blocked:
            return
        try:
            for group in self.pairer.push(key, self._time(), msg):
                self._observe(group)
        except (ValueError, OverflowError, TypeError) as exc:
            self.blocked = True
            result = self._result(msg.header)
            result.reason = 'run_invalid'
            self.output.publish(result)
            self.get_logger().error(f'Replay held until a new run: {exc}')

    def _observe(self, group):
        capture, _, image = group['image']
        depth_t, _, depth = group['depth']
        _, _, info = group['info']
        result = self._result(image.header)
        result.pair_skew_ns = abs(capture - depth_t)
        now = self._time()
        if max(capture, depth_t) > now:
            raise ValueError('future sample')
        bounds = min(capture, depth_t) + LIFETIME - result.clock_uncertainty_ns
        modes = (image.encoding, depth.encoding)
        if self.modes is None:
            self.modes = modes
        if self.modes != modes or rectified_camera(info) != self.camera:
            raise ValueError('profile or sensor mode changed')
        if any((m.height, m.width) != (self.camera.height, self.camera.width)
               for m in (image, depth)):
            raise ValueError('incompatible dimensions')
        try:
            if now >= bounds:
                raise Rejected('expired_input')
            candidate = observe_post(
                gray_image(image), axial_depth(depth, self.profile['depth_units']),
                self.camera, self.profile['marker_id'], self.profile['edge_m'])
            x, y, z = candidate.optical_m
            if not self.profile['min_z_m'] <= z <= self.profile['max_z_m']:
                raise Rejected('outside_profile')
            if self._time() >= bounds:
                raise Rejected('expired_output')
        except Rejected as exc:
            result.reason = str(exc)
        else:
            result.ttl.nanosec = LIFETIME - max(0, capture - depth_t)
            result.estimate.pose.position.x = x
            result.estimate.pose.position.y = y
            result.estimate.pose.position.z = z
            # Isotropic position-only model for this profile. Rotation is unknown.
            for i in (0, 7, 14):
                result.estimate.covariance[i] = float(self.profile['xyz_sigma_m'] ** 2)
            result.quality = Observation.METRIC_POSITION
            result.reason = 'depth_and_square_consistent'
        self.output.publish(result)


def main(args=None):
    """Run one local observation session."""
    rclpy.init(args=args)
    node = None
    try:
        node = PostNode()
        rclpy.spin(node)
    except KeyboardInterrupt:
        pass
    finally:
        if node is not None:
            node.destroy_node()
        if rclpy.ok():
            rclpy.shutdown()
