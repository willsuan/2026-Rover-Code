# Motion from one downward-looking crop

[Results](RESULTS.md) · [Recorded input](../../tools/rover_lab/floor_motion.md) · [Mount check](../../tools/rover_lab/camera_setup.md) · [Design and primary comparison](PROTOCOL.md) · [Native sampler](../../tools/ground_alignment/README.md) · [Earlier stereo observer](../visual_motion/README.md)

When repeated stripes make optical flow ambiguous, try estimating translation directly by aligning the texture against the expected floor plane. A calibrated gyro supplies rotation. Camera height supplies the distance scale. The [geometry](plane.py) can run alone. It needs neither encoder speeds nor motor requests. The [observer](observer.py) carries a short displacement prior, clears it on a lost measurement and emits a cause when a pair cannot be used.

[Inputs](inputs.py) add a local velocity estimate from issued commands and body rotation. The single-camera model (`mono`) combines this with the ground estimate. The two-camera version (`dual`) can also use the earlier stereo estimates. Each model uses a bounded causal convolution and emits per-axis weights, a bounded velocity correction and an estimated error scale. [Streaming](online.py) needs no deep learning runtime. Training uses 48 epochs of AdamW on the full set and evaluates each checkpoint on separate development drives.

## Consume a measured interval

```python
from pathlib import Path
from ground_motion import model, online

net = model.Model.load(Path("run/ground-gate"), "mono")
stream = online.Stream(net, up_in_body, initial_left)
reading = stream.update(1, commands, body_rates, next_left)
```

* Supply a unit up vector at rest and calibrated body angular velocities in rad/s. Use the [stereo study's](../visual_motion/PROTOCOL.md) exact camera and frame conventions, including a nominal body reference height of 414 mm above locally horizontal ground. A changed mount or sloping surface biases metric scale. The placeholder rig is not a measured CU calibration.
* Commands are the five completed 20 ms intervals in left/right m/s. Body rates are six boundary samples with the first shared with the preceding block. Grayscale images are rectified 120 × 192 uint8 at 100 ms intervals. Increase the index by exactly one. The caller must validate clocks, units and calibration before supplying any decoded arrays. A missing image is `None`. The dual model takes right images in the final positional argument and can continue with the left only. A right image without a corresponding left is invalid.
* The result reports local pose relative to start, mid-interval forward and lateral m/s, yaw rate, per-source availability and weights, missing-measurement causes and the predicted error scale. Each axis always has a local estimate. With no accepted camera evidence the result is exactly that local estimate. Treat the scale as diagnostic. The five-second synthetic calibration is not a motion authorization.
* A rejected required interval terminates the reader. No interpolation over a missing gyro or duplicate request block. To continue after a broken sequence, start a separate observation with a new stationary reference.

## Reproduce the full experiment

Use the [same environment](../visual_motion/README.md) and existing checked-in local and stereo observation profiles. No earlier training artifacts are required. The test set repeats physical motion under different appearances. Do not pool those repeats as independent drives.

```sh
export PYTHONPATH="$PWD/experiments:$PWD/ros2_ws/src/rover_replay:$PWD/ros2_ws/src/perception"
export VECLIB_MAXIMUM_THREADS=1 OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 MKL_NUM_THREADS=1
r=run
g="$r/ground-motion"
m="$r/ground-gate"
d="$r/ground-choice.json"
python -m ground_motion.generate "$g" fit0 fit1 fit2 fit3 dev calibration
python -m ground_motion.train "$g" "$m" mono dual
python -m ground_motion.evaluate "$g" "$m" "$d"
python -m ground_motion.generate "$g" test compound bands dust soft gap blind raised pitch bands_raised bands_pitch
python -m ground_motion.evaluate "$g" "$m" "$d" --score "$r/ground-results.json"
python -m pytest -q experiments/ground_motion
```

Use separate storage and append `--pilot` to every program for a small execution check. Use `--verify` to regenerate and compare each artifact. The generator can run separate partitions independently. Compare CPU results on the original numerical stack before moving training to CUDA. Keep any retraining under distinct names.

## Profile the raw image path

Build the [extension](../../tools/ground_alignment/README.md) and put its directory on `PYTHONPATH`. Run

```sh
python -m ground_motion.bench "$g" "$m" "$d" "$r/ground-stream.json" --timing "$r/ground-timing.json"
python -m ground_motion.bench "$g" "$m" "$d" "$r/ground-stream.json" --verify --timing "$r/ground-timing-verify.json"
```

This regenerates 16 evenly spaced drives per test condition with all 51 exposures, checks the original image and trajectory digests, and compares four versions on each 100 ms interval. `stereo` runs the frozen reference, `mono` the Python single-camera path, `native` that same model with the C++ kernels and `dual` the combined model with those kernels. The order rotates so each implementation visits each position and follows each other method once per four orders.

Times cover the update from decoded pixels, commands and inertial measurements through pose estimation. They exclude initialization, acquisition, transport and rendering. Both endpoints must have delivered images for an interval to count toward paired latency. Gap latency is listed separately. Timing is outside the replay identity. The replay pins the exact compiled extension, input IDs, raw measurements, model identities, streaming outputs and maximum errors against batch inference.
