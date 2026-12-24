# Ground registration kernels

[Use and compare the complete observers](../../experiments/ground_motion/README.md) · [Measurement assumptions](../../experiments/ground_motion/PROTOCOL.md)

Two optional C++17 kernels replace part of the single-camera ground alignment. `search` evaluates the coarse displacement candidates. `terms` projects each source point into the other view and computes the residual and four Jacobian columns for position and gain. Both are single threaded. The Python driver owns the mount, rotation estimate, search prior, normal equations, threshold checks and temporal filter.

The fixed limits match the 192 × 120 rectified fixture, 109 px focal length, 95.25 / 59.25 px principal point, row 80 stop, up to 630 points and 118 starts. Projected coordinates are rounded to 1/32 px with nearest-even ties under the default floating-point environment. Samples are float32 intensity and Sobel derivatives from 8-bit images. Accumulations are double. The nominal implementation uses C-contiguous arrays with no implicit conversion. Probe the last accepted row, the 250 mm projection cutoff and both derivative directions when porting. The adapter borrows its inputs only for a synchronous call. A caller must keep the arrays alive and immutable during that call.

## Local build

From the repository root, with CMake ≥3.16, a C++17 compiler, Python ≥3.10, NumPy and pybind11 (tested with 2.13.6), run

```sh
b=build/ground
cmake -S tools/ground_alignment -B "$b" -DCMAKE_BUILD_TYPE=Release \
  -DPython_EXECUTABLE="$(command -v python)" -Dpybind11_DIR="$(python -m pybind11 --cmakedir)"
cmake --build "$b" --config Release
ctest --test-dir "$b" -C Release --output-on-failure
export PYTHONPATH="$PWD/$b:$PWD/experiments:$PWD/ros2_ws/src/perception:$PWD/ros2_ws/src/rover_replay"
python -c 'import _ground_alignment'
python -m pytest -q experiments/ground_motion/test_native.py
```

On a multi-configuration build the module can land in `$b/Release`. Set `-DGROUND_ALIGNMENT_PYTHON=OFF` to build just the freestanding checks. The experiment's normal observer does not require the extension. To select this implementation explicitly, supply `geometry=native.Native` to `ground_motion.online.Stream`.

The benchmark rejects different measured features, refusal reasons or single-camera trajectories. It also compares the streamed neural predictions against the batched versions within recorded numerical tolerances. Run against the exact target build before accepting a port. Fused operations, rounding mode and OpenCV remapping can change the result. Preserve the reference path and report any discrepancy.

## Tiled disparity fit for camera return

The same extension supplies `plane_maps` and `plane_step` for the [recovery observer](../../experiments/visual_motion/reacquire/ACCELERATION.md). These use a different grid from the 630-point motion sampler. The six unknowns are the coefficients of disparity against optical ray coordinates, relative vertical shift, gain and brightness offset. The crop is columns 18 through 173 and rows 22 through 77. This places 8,736 pixel centers in 91 equal tiles. The maps convert midpoint coordinates to both eye images. Each map is an 8,736 × 1 × 2 float32 array for OpenCV bilinear remapping.

Each tile sums the weighted normal matrix and right-hand side over its 96 measurements. For the more robust iterations, the local shift is the ratio between the third element of the right-hand side and the corresponding diagonal plus 0.0001. The median of those 91 shifts gives the common center. All rows in a tile have the same final reliability multiplier. Apply this multiplier once to the whole tile system and add the resulting matrices. This saves a second pass over the image gradient rows. Floating-point grouping differs from the [original solver](../../experiments/ground_motion/rig_check.py). The [audit](../../experiments/visual_motion/reacquire/fast_audit.py) tests the resulting decisions.

The [Python adapter](../../experiments/visual_motion/reacquire/fast_plane.py) retains brightness derivatives, the OpenCV sampler, conditioning ridge, update gain, six-variable linear solve and all correspondence thresholds. Rebuild the extension with the instructions above. Run `python -m pytest -q experiments/visual_motion/reacquire/test_accelerated.py` with that build first on the module path. Check that the native tests execute. A missing extension causes an explicit skip outside the full offline runner.
