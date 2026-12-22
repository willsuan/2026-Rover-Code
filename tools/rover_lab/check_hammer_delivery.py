"""Run the pinned ONNX export on an isolated Humble graph, with one frame in flight."""

import argparse
import json
import os
import time

import cv2 as cv
import numpy as np

from test_hammer_onnx import MODEL, silhouette


def main(count):
    """Alternate a selected transport fixture with an empty frame. No live inputs."""
    if (os.environ.get('ROS_LOCALHOST_ONLY') != '1' or os.environ.get('ROS_DOMAIN_ID') != '72'
            or not __debug__ or count < 2 or count % 2):
        raise SystemExit('Use localhost domain 72, normal Python and a positive even count')

    import rclpy
    from diagnostic_msgs.msg import DiagnosticArray
    from rclpy.executors import SingleThreadedExecutor
    from rclpy.node import Node
    from sensor_msgs.msg import Image
    from vision_msgs.msg import Detection2D, Detection2DArray
    from perception.yolo_node import YoloNode

    scope = '/fixture_onnx'
    topic = scope + '/synthetic'
    t0 = time.perf_counter_ns()
    rclpy.init(args=['--ros-args', '-r', '__ns:=' + scope, '-r', '/image:=' + topic,
                     '-p', 'backend:=hammer_onnx_cpu', '-p', 'model_path:=' + str(MODEL),
                     '-p', 'process_every_n:=1'])
    node = YoloNode()
    peer = Node('evaluation')
    executor = SingleThreadedExecutor()
    executor.add_node(node)
    executor.add_node(peer)
    initialized = (time.perf_counter_ns()-t0)/1e6
    arrays, bests, health = [], [], []
    intervals = []

    def until(ready):
        end = time.monotonic() + 8
        while not ready():
            if time.monotonic() >= end:
                raise RuntimeError('missing expected local endpoint or message')
            executor.spin_once(timeout_sec=.01)

    try:
        assert node.model is not None and node.backend == 'hammer_onnx_cpu'
        assert node.count_publishers(topic) == 0
        source = peer.create_publisher(Image, topic, node.image_qos)
        for cls, name, received in (
            (Detection2DArray, 'perception/detections', arrays),
            (Detection2D, 'mission/object_detection', bests),
            (DiagnosticArray, 'perception/yolo_status', health),
        ):
            peer.create_subscription(cls, name, received.append, 10)
        until(lambda: all(pub.get_subscription_count() == 1 for pub in (
            source, node.detections_pub, node.best_detection_pub, node.status_pub)))
        assert node.debug_pub.get_subscription_count() == 0
        assert node.count_publishers(topic) == 1
        shapes = [silhouette(), np.full((720, 1280, 3), 114, np.uint8)]
        inputs = [node.bridge.cv2_to_imgmsg(x, encoding='bgr8') for x in shapes]
        warm = 8
        for i in range(count+warm):
            assert node.count_publishers(topic) == 1
            msg = inputs[i % 2]
            msg.header.frame_id = 'synthetic_' + str(i % 2)
            msg.header.stamp.sec = 1+i
            start = time.perf_counter_ns()
            source.publish(msg)
            until(lambda: len(arrays) == i+1 and len(health) == i+1 and len(bests) == i//2+1)
            elapsed = (time.perf_counter_ns()-start)/1e6
            assert health[i].header == arrays[i].header == msg.header
            assert health[i].status[0].message == 'processed'
            if i % 2:
                assert not arrays[i].detections
            else:
                assert bests[-1].header == msg.header and bests[-1] in arrays[i].detections
                pred = bests[-1].results[0].hypothesis
                assert pred.class_id == 'hammer' and abs(pred.score-.851) < .02
                assert abs(bests[-1].bbox.center.position.x-128.8) < 1.
            if i >= warm:
                intervals.append(elapsed)
        assert node.frame_count == count+warm and len(bests) == (count+warm)//2
        stats = dict(opencv=cv.__version__, init_ms=initialized, timed=count, warmup=warm,
                     total_arrays=len(arrays), total_best=len(bests), total_status=len(health))
        for k, name in enumerate(('selected_224x160', 'empty_1280x720')):
            values = np.asarray(intervals[k::2])
            stats[name] = dict(zip(('p50_ms', 'p95_ms', 'p99_ms', 'worst_ms'),
                                   np.quantile(values, [.50, .95, .99, 1.]).tolist()))
        print(json.dumps(stats, indent=2))
    finally:
        executor.shutdown()
        peer.destroy_node()
        node.destroy_node()
        rclpy.shutdown()


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--count', type=int, default=100)
    parser.add_argument('--threads', type=int, default=2)
    options = parser.parse_args()
    if options.threads < 1:
        parser.error('expected a positive CPU thread request')
    cv.setNumThreads(options.threads)
    main(options.count)
