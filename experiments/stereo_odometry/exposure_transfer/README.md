# Exposure balance in stereo odometry

[Question and decision rules](PROTOCOL.md) · [Development](DEVELOPMENT.md) · [Results](RESULTS.md) · [Secondary checks](SENSITIVITY.md) · [Frozen camera reader](../trails/scale.py)

A stereo camera can lose a metric track even when the scene is still visible in one eye. This experiment asks how much can be recovered by changing **only the pixels entering an existing estimator**. It uses previously studied recordings from the [Devon Island traverse](https://asrl.utias.utoronto.ca/datasets/devon-island-rover-navigation/rover-traverse.html). These are pushcart observations. The paired glare, unequal exposure and veil conditions are artificial transformations of those observations. The recorded study uses no rover commands, newly recorded field faults or generated camera viewpoints.

For a shareable, interactive example, [build the simulated quarry review](demo/README.md). It uses original synthetic stereo pairs with known poses, no recorded imagery and the same six camera readers. Its measurements are separate from the survey results.

## What changes

The baseline is the fixed [reduced Trails reader](../trails/TUNING.md). Each stereo exposure receives one of six treatments, with identical calibration, feature detection at 5/8 scale, full-resolution recovery, original-size stereo patch search and four-interval motion refinement. A camera gap breaks the chain. There is no alignment, newly fitted metric scale, pose feedback or future frame in the image correction.

* **Raw** passes the received exposure through unchanged. In the original condition all recorded feature hashes, losses and metric increments must reproduce the archived reduced Trails records.
* **Uniform** applies the earlier [simulated reader's weighted normalization](../../precision_motion/exposure/optics.py) to every pair. Its attenuation of dark texture is a particular risk here.
* **CLAHE** uses OpenCV contrast-limited adaptive histogram equalization on each lens, clip limit 2 on an 8 × 6 grid.
* **Local** applies the new wide-area detail normalization to every pair. This checks whether a quality gate matters.
* **Switch** applies CLAHE only on the same pairs as the adaptive correction. This checks whether the simplest conditional treatment suffices.
* **Adaptive** uses two current-image tests. Severe disagreement between lenses invokes local normalization in both. Shared bright low contrast with little clipping invokes a smaller detail boost. Other images pass through unchanged. See [the exact thresholds](reader.py).

All six treatments distinguish an absent stereo pair from a delivered uniform image. An explicitly unusable exposure breaks both adjacent intervals. An invalid calibration or nonmonotonic clock aborts the reader. The labels and artificial disturbance parameters are confined to the [replay generator](faults.py).

### Why there are two corrections

The normalizer estimates a smooth illumination field from a 64 × 48 area average blurred by three grid pixels. It upsamples only that field, subtracts it from the original-resolution eye and estimates local RMS contrast the same way. For detail `d`, it applies

```text
gain = clamp(30 / sqrt(smooth(d²) + 4), 1, 10)
output = round(125 + gain × d)
```

The 24-pixel effective blur is wider than the 11 × 11 stereo correlation window. The floor and upper gain limit reduce amplification of noise. For a shared veil the smaller boost simply adds `0.4 × d` to the received image. Both outputs are clipped to 8 bits. A saturated patch still contains no recoverable texture.

### Recorded versus altered

The transfer study reuses sections 22, 08, 21, 12 and 20 only. The image intervention is a deterministic moving field drawn independently of pose and scene content. Each pass uses a section and cycle seed. Glare clips both eyes with a shared bright source. Unequal exposure combines a moving light in one lens with a different response in the other. Veil compresses contrast while keeping the result inside the intensity rails. These are controlled stress tests. Their frequency and severity cannot be inferred for a camera in the field.

## Check the published counts

From the repository root, the following command needs only Python 3.10 or later. It checks table completeness, support, gains, losses, threshold ordering, treatment counts and agreement between the two 10 m calculations. It then prints the success rate on the three artificial conditions for each reader and section. A table check cannot verify the underlying images or positions.

```bash
python experiments/stereo_odometry/exposure_transfer/audit_tables.py
```

## Reproduce locally

Use the [full offline test environment](../../../tools/offline/README.md), with the [sparse solver](../../../tools/stereo_window/README.md) and [stereo patch module](../trails/CMakeLists.txt) on the Python import path. Run from the repository root in Bash. The recorded study uses one numerical worker. Set `root` to an authorized local copy of the five `grey-rectified-512x384-sNN.zip` archives and `rover-traverse-logs.zip`. Set `run` to an empty private output directory outside the checkout. No downloads occur.

```bash
set -e
export VECLIB_MAXIMUM_THREADS=1 OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 MKL_NUM_THREADS=1
export PYTHONPATH="$PWD/experiments:$PWD/ros2_ws/src/rover_replay:$PWD/ros2_ws/src/perception:${PYTHONPATH:-}"
python -c 'import _stereo_patch, _stereo_window'
python -m pytest -q experiments/stereo_odometry/exposure_transfer
root="${root:?set the local archive directory}"
run="${run:?set a private run directory}"
```

If the two native modules are missing, build them in the same Python environment with CMake 3.21 or newer before testing.

```bash
build="$(mktemp -d)"
for source in tools/stereo_window experiments/stereo_odometry/trails
do
  local_build="$build/$(basename "$source")"
  cmake -S "$source" -B "$local_build" -DCMAKE_BUILD_TYPE=Release \
    -DPython_EXECUTABLE="$(command -v python)" -Dpybind11_DIR="$(python -m pybind11 --cmakedir)"
  cmake --build "$local_build" --parallel 1
  export PYTHONPATH="$local_build:${PYTHONPATH:-}"
done
```

Use the archived reduced observations if available. Otherwise reconstruct those with the original [camera-only recorder](../trails/record.py). The transfer capture verifies the full causal predictions on every original exposure and checks the perturbed streams for matching clocks and received pixel digests.

```bash
refs="$run/reduced"
python -m stereo_odometry.trails.record "$root" "$refs" 22 08 21 12 20 --method reduced
out="$run/observations"
for split in dev check eval
do
  python -m stereo_odometry.exposure_transfer.capture "$root" "$refs" "$out" "$split"
  python -m stereo_odometry.exposure_transfer.score "$root" "$refs" "$out" "$split"
  python -m stereo_odometry.exposure_transfer.score "$root" "$refs" "$out" "$split" --verify
done
python -m stereo_odometry.exposure_transfer.timing "$root" "$refs" "$out" "$run/latency.json"
python -m stereo_odometry.exposure_transfer.report "$root" "$refs" "$out" experiments/stereo_odometry/exposure_transfer --verify
python -m stereo_odometry.exposure_transfer.sensitivity "$root" "$refs" "$out" experiments/stereo_odometry/exposure_transfer/sensitivity.csv --retain-failure --show-coverage --verify
python -m stereo_odometry.exposure_transfer.treatments "$root" "$refs" "$out" experiments/stereo_odometry/exposure_transfer/treatments.csv --verify
```

The full replay can take over an hour. Capture resumes at complete condition and reader boundaries. Add `--verify` to capture to recompute every image and compare every archived observation. Each split has a manifest. Scoring verifies the manifest and all observations before reading survey coordinates. The loss checks do not read any survey. Use the same software and native binaries for byte verification. Timing makes fresh measurements, with exact output checks across both method orders.

The last three commands check the aggregate tables and figure, repeat the 10 m arithmetic from individual relative transformations and compare support when treatment changes. For a separate export, replace those repository paths with fresh local destinations and omit `--verify`. The independent calculation exceeded the 1 nanometre statistic tolerance once, for Uniform with the veil on section 12. Without `--retain-failure` the strict command stops there. The flag records the failure in the table and prints it. Counts must match exactly either way. See the [arithmetic check](SENSITIVITY.md#observed-discrepancy).

**Keep the local records private.** Only summary statistics and source identities belong in a general review. No images, transformed images, positions or camera trajectories ship here.
