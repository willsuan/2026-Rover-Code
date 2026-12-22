"""Loopback-only integration and latency screen for a stationary synthetic board.

One frame group in flight. No camera, robot, coordinate transforms or actuator topics.
"""

import argparse
import json
import os
from pathlib import Path
import tempfile
import time

import numpy as np


def run(count):
    """Check actual input/output subscriptions and report steady-state latencies."""
    if (os.environ.get('ROS_LOCALHOST_ONLY') != '1'
            or os.environ.get('ROS_DOMAIN_ID') != '72' or not __debug__):
        raise SystemExit('Use ROS_LOCALHOST_ONLY=1 ROS_DOMAIN_ID=72 and normal Python mode')
    if not 1 <= count <= 1000:
        raise ValueError('choose between 1 and 1000 timed triples')

    import rclpy
    from cv_bridge import CvBridge
    from rclpy.executors import SingleThreadedExecutor
    from rclpy.node import Node
    from rclpy.parameter import Parameter
    from rclpy.qos import qos_profile_sensor_data
    from rclpy.time import Time
    from rover_interfaces.msg import Observation
    from sensor_msgs.msg import CameraInfo, Image

    from make_post_fixture import render
    from perception.post_node import PostNode

    names = {k: '/test_post/' + k for k in ('image', 'depth', 'info')}
    profile = dict(
        serial='test_camera', frame='left_optical', calibration='test_v1', run='fixture',
        epoch=1, marker_id=1, edge_m=0.15, depth_units='axial_m', role='practice_post',
        rectified_registered=True, same_clock=True, clock_bound_ns=1_000_000,
        xyz_sigma_m=0.02, min_z_m=1.0, max_z_m=3.0, topics=names,
        camera=dict(width=1280, height=720, fx=560.0, fy=560.0, cx=639.5, cy=359.5))
    rclpy.init(args=['--ros-args', '-r', '__ns:=/test_post'])
    peer = Node('fixture')
    with tempfile.TemporaryDirectory() as tmp:
        path = Path(tmp) / 'profile.json'
        path.write_text(json.dumps(profile))
        node = PostNode(parameter_overrides=[Parameter('profile_path', value=str(path))])
    executor = SingleThreadedExecutor()
    executor.add_node(node)
    executor.add_node(peer)
    results = []

    def until(condition):
        deadline = time.monotonic() + 5
        while not condition():
            if time.monotonic() >= deadline:
                raise AssertionError('delivery timeout or unexpected peer')
            executor.spin_once(timeout_sec=0.01)

    bridge = CvBridge()

    def inputs(marker):
        gray, z = render(17, marker_id=marker)
        image = bridge.cv2_to_imgmsg(np.pad(gray, ((120, 120), (320, 320)),
                                           constant_values=255), encoding='mono8')
        depth = bridge.cv2_to_imgmsg(np.pad(z, ((120, 120), (320, 320)),
                                           constant_values=np.nan), encoding='32FC1')
        info = CameraInfo()
        info.width, info.height = 1280, 720
        info.k = [560., 0., 639.5, 0., 560., 359.5, 0., 0., 1.]
        info.p = [560., 0., 639.5, 0., 0., 560., 359.5, 0., 0., 0., 1., 0.]
        return dict(image=image, depth=depth, info=info)

    def send(group, age_ms=0, again=False):
        start = time.perf_counter_ns()
        ns = peer.get_clock().now().nanoseconds - age_ms * 1_000_000
        n = len(results)
        for key, message in group.items():
            if not again:
                message.header.frame_id = 'left_optical'
                message.header.stamp = Time(nanoseconds=ns).to_msg()
            publishers[key].publish(message)
        until(lambda: len(results) == n + 1)
        elapsed_ms = (time.perf_counter_ns() - start) / 1e6
        result = results[-1]
        assert result.sequence == n + 1
        if not again:
            assert result.header == group['image'].header
        return result, elapsed_ms

    try:
        assert all(peer.count_publishers(name) == 0 for name in names.values())
        publishers = {k: peer.create_publisher(CameraInfo if k == 'info' else Image,
                                                name, qos_profile_sensor_data)
                      for k, name in names.items()}
        peer.create_subscription(Observation, 'perception/observations', results.append, 1)
        until(lambda: node.output.get_subscription_count() == 1 and
              all(pub.get_subscription_count() == 1 for pub in publishers.values()))
        good = inputs(1)
        bad = inputs(2)
        expired, _ = send(good, age_ms=250)
        assert expired.quality == Observation.INVALID and expired.reason == 'expired_input'
        wrong, _ = send(bad)
        assert wrong.quality == Observation.INVALID and wrong.reason == 'wrong_marker'
        ms = []
        for i in range(count + 8):
            out, duration = send(good)
            assert out.quality == Observation.METRIC_POSITION, out.reason
            assert out.calibration_id == 'test_v1' and out.sensor_id == 'test_camera'
            assert out.ttl.nanosec == 200_000_000 and out.pair_skew_ns == 0
            assert abs(out.estimate.pose.position.z - 1.3125) < 0.005
            assert abs(out.estimate.covariance[14] - 0.0004) < 1e-9
            if i >= 8:
                ms.append(duration)
        repeated, _ = send(good, again=True)
        assert node.blocked and repeated.quality == Observation.INVALID
        assert repeated.reason == 'run_invalid'
        assert len({m.observation_id for m in results}) == len(results)
        summary = dict(timed_triples=count, warmup=8, received=len(results),
                       p50_ms=float(np.median(ms)), p95_ms=float(np.quantile(ms, 0.95)),
                       p99_ms=float(np.quantile(ms, 0.99)), worst_ms=max(ms))
        print(json.dumps(summary, indent=2))
    finally:
        executor.shutdown()
        peer.destroy_node()
        node.destroy_node()
        rclpy.shutdown()


if __name__ == '__main__':
    args = argparse.ArgumentParser(description=__doc__)
    args.add_argument('--count', type=int, default=100)
    run(args.parse_args().count)
