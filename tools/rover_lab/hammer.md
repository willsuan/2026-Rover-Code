# Pinned hammer ONNX replay

The default backend stays `ultralytics`. The explicit `hammer_onnx_cpu` option uses OpenCV DNN and needs no Ultralytics installation. Only the checked-in single-class export with the exact [reviewed digest](../../ros2_ws/src/perception/perception/hammer_onnx.py) and the single class name `hammer` is accepted. The file is read once, checked, and loaded from that same byte buffer. An invalid export leaves the detector unavailable. No silent backend substitution.

The input is uint8 BGR. Fit within 640 × 640 while keeping aspect ratio, pad with 114, swap to RGB, normalize by 255 and supply float NCHW. Require a finite 1 × 5 × 8400 array of centre x, centre y, width, height and one score. Filter scores strictly above the threshold. Undo the exact resize and asymmetric padding, clip to the source image, discard padding-only boxes and suppress overlaps above 0.7 IoU. The score is a detector output, not a calibrated probability of a valid grasp.

## Local tests

From the repository root, use an isolated Python environment with NumPy and one OpenCV distribution. The tests use the model already in the checkout. No network retrieval or camera is needed.

```sh
export PYTHONPATH="$PWD/ros2_ws/src/perception"
python tools/rover_lab/test_hammer_onnx.py -v
d="$(mktemp -d)"
python tools/rover_lab/benchmark_hammer.py --blocks 10 --per-block 20 --out "$d/bench"
```

The nonempty input is a selected hand-drawn proxy that elicits a high response on a portion of the tool. It is useful for a delivery regression. It gives no evidence about accuracy on a real hammer. The other image is uniform 1280 × 720. Both are prepared before timing. Measurements include normalization, inference, coordinate restoration and suppression. Read per-block load, first-call and steady results separately. Check the complete output before timing a new library or model.

| ARM Mac sample, 200 timed calls per request | 1 requested | 2 requested | 4 requested |
| --- | ---: | ---: | ---: |
| OpenCV 4.11 p95 | 83.3 ms | 34.5 ms | 34.6 ms |
| OpenCV 5.0 p95 | 77.9 ms | 27.0 ms | 26.4 ms |
| OpenCV 5.0 process CPU time / wall time | 1.0 | 5.6 | 5.6 |

All three requests returned 10 from `getNumThreads()` on this host. Do not treat the requested number as a CPU reservation. OpenCV 5 also warned that its new engine did not implement explicit target selection. Recheck resource use and numerical behavior under target load. These two software environments differ in Python, NumPy and OpenCV versions. This comparison cannot identify a single cause.

## Local ROS subscriber check

Run only with a separately sourced, isolated Humble build and no connected devices. Leave the laptop wheels out of this environment.

```sh
ROS_LOCALHOST_ONLY=1 ROS_DOMAIN_ID=72 python3 tools/rover_lab/check_hammer_delivery.py --count 100
```

The script selects the pinned backend, sets stride one, creates a synthetic source and separate subscribers, and sends one image at a time. It checks source headers, actual model scores, restored image coordinates, best-box membership, empty results and per-image status. The timer starts at a prepared message's publication and stops when all expected responses are consumed. It excludes sensor capture, driver latency, competition traffic and control. The isolated benchmark sets OpenCV thread requests only in its own process. Do not apply this globally in a shared node container.
