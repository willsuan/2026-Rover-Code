# Audit motion from stereo, body rotation and the issued requests

[ROS 2 recording](sensor_bag.md) · [Rate input](rates.md) · [Return after loss](gap_review.md) · [Motion experiment](../../experiments/visual_motion/PROTOCOL.md) · [Reader](visual_review.py) · [Example](make_visual_fixture.py)

Use this passive reader on a copy of one recording. It accepts either zero or six measured wheel channels. It has no live transport or actuation. The body sensor supplies angular velocity and an independent stationary up direction. There is no requirement for the stereo camera to supply a vendor pose.

## Repeat the diagnostic

Use Python 3.11, NumPy 1.26.4 and OpenCV 4.11. The example generator also needs MuJoCo 3.3.7. Scoring and review require neither a simulator nor a training framework. From the repository root, in that environment, run

```sh
export PYTHONPATH="$PWD/experiments:$PWD/ros2_ws/src/rover_replay:$PWD/ros2_ws/src/perception"
d=run/visual-357
python tools/rover_lab/make_visual_fixture.py "$d" --index 357 --variant clean --layout none
python tools/rover_lab/visual_review.py "$d" "$d/review.json"
python tools/rover_lab/visual_review.py "$d" "$d/review.json" --reference "$d/reference.json" --score "$d/score.json"
```

Repeat against existing outputs with `--verify` on each command. Use different folders for changes. A fixture is a deterministic re-creation of a simulated drive, including a stationary segment conditioned on the measured zero. No pose label enters the estimator. The final step reprocesses the entire recording and checks the saved estimate before opening the result for scoring.

Here are endpoint errors in **mm** on the known failure 357. Each row uses the same chassis motion. In each layout, the camera and local paths share the body gyro. The `direct` column uses geometric alignment with photometric refinement and the local fallback. The other camera columns use the trained combination. The local reference without images is 1,433.3 mm for no encoders and 1,334.9 mm for six. The slight difference from the rates-only example comes from the distinct heading measurement.

| Variant | Intervals without a usable image estimate / 50 | Direct, none | Trained, none | Trained, six |
|---|---:|---:|---:|---:|
| clean | 0 | 6.9 | 15.0 | 16.0 |
| bands | 0 | 45.8 | 581.1 | 843.9 |
| dust | 0 | 23.5 | 101.9 | 219.2 |
| soft | 0 | 72.4 | 28.9 | 76.5 |
| gap | 9 | 101.8 | 95.0 | 21.1 |
| blind | 50 | 1,433.3 | 1,433.3 | 1,334.9 |

This is one deliberately selected slip case. Repetition can defeat either a geometric check or a trained model. Valid correspondences alone cannot certify translation. Keep the original images and run the [independent comparison](../../experiments/visual_motion/RESULTS.md) before interpreting individual differences.

## Record the next trial

1. Keep the [rates file](rates.md) exactly as acquired, including the initial 101 rest samples, subsequent issued left/right requests, independently monitored horizontal turn rate and every available wheel channel in physical order. Use a fresh launch identity for each acquisition. Keep `origin` accurate in every file. Record clock mappings outside the device clocks before attempting the joined review.
2. Save `frames/run.json` as a `rectified-stereo-v1` manifest. Include run, origin, camera serial, epoch, optical frame, calibration ID and `camera` with width, height, f_px, cx_px, cy_px, offset_px, baseline_m and span. The rectified left/right focal lengths and vertical principal points must match. The offset is right minus left horizontal principal point. Span is the disparity search width. Store one unmodified `.npz` per delivered pair with only `left` and `right` arrays of unsigned 8-bit grayscale pixels at the declared shape. Preserve exposure and availability timestamps.
3. Store `body.json` as `body-camera-record-1` with the same run, epoch and origin. Supply the IMU `source` and `calibration` IDs, `axes` set to `forward-left-up` and `units` to `ms-radps-m`. Include a rigid 4×4 `body_from_optical` transform from left optical right/down/forward to chassis forward/left/up in metres. Specify `usable_rows` as the exclusive lower bound of the feature region starting at row zero. Supply `up_at_rest`, a three-component observed up direction in body coordinates. Attach `rates_sha256` and `camera_sha256` over the exact bytes of the rates file and camera manifest respectively.
4. Supply `gyro` in the body file with one sample per 20 ms rate opportunity, including all initial stationary readings. Each uses `index`, `taken`, `received_ms`, `healthy`, `known_stationary` and a three-axis `rad_s` vector. The first 100 readings estimate bias. The next initializes integration. Observed turn disagreement with the rates file is logged in rad/s. It can expose a sign, synchronization or calibration problem. Inspect these measurements independently even if the final position is close.
5. Supply `pairs` in the body file with one item at launch and every 100 ms after launch. Each delivered item has a unique `sample` and a `sha256` over the corresponding NPZ bytes. Match each to one ordered observation in the frame manifest. Its fields are `sample`, `file`, `epoch`, `frame`, `calibration`, `left_ns`, `right_ns`, `ready_ns` and `clock_bound_ns`. Use the same clock epoch as rates. Allow at most 2 ms total alignment error including stated uncertainty and require availability within the interval. Explicit `null` denotes an opportunity with no delivered pair. A single internal gap invalidates two adjacent motion intervals. Never fill a gap by copying pixels.
6. Keep the optional [independent pose record](rates.md) out of every input above. Use one pose per completed block in the launch frame with corresponding millisecond stamps. Its source must differ from the rate stream, IMU and camera. Checksums, timing agreement and distinct labels detect mismatches. The team must still verify physical independence and calibration.

Read `missing` as a count of motion intervals with no usable optical estimate, including solver failures. Review each interval's `available` flags, `reasons`, `weights`, estimates and local alternative. The reader refuses a required rate discontinuity, a bad gyro zero, a changed payload or a timestamp conflict. A different valid mount, crop or optical model selects the geometric guard and suppresses the trained camera result. That guard still uses the local motion model as fallback. Even an exact calibration match cannot establish that the synthetic camera model transfers to real images. This report must never determine arrival, enable motion or clear a fault.
