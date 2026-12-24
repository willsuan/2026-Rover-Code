# Fast projection and tire samples

This optional C++17 backend implements the [reference geometry](../../experiments/terrain_forecast/preview.py) and [track sampling](../../experiments/terrain_forecast/tracks.py) for the synthetic camera experiment. It accepts the exact disparity encoding for that fixture. It consumes observations and proposed paths, never terrain labels. It has no ROS or device dependency.

* The [projector](projection.hpp) stores normalized optical rays from the reference mounting transform. For each frame it selects returns inside the same body-frame bounds and solves five robust weighted plane fits. A small symmetric eigensystem screens for ill-conditioning. The normal equations use elimination only after that screen.
* A counting pass partitions returns by cell. Local order statistics give the median without a global sort. Fewer than two returns means unobserved. A failed global fit or too few supported cells clears the entire grid.
* [Sampling](sampling.hpp) uses one shared observation for every alternative. The [adapter](../../experiments/terrain_forecast/native.py) computes each midpoint and rotation once. Samples outside the measured field keep zero support. Invalid dimensions, unsupported layouts, out-of-range grid values and non-finite inputs fail explicitly.
* This replaces geometry only. Model execution and all fits in the fixed comparison use NumPy or PyTorch. The batch path in [dataset.py](../../experiments/terrain_forecast/dataset.py) remains independent of the C++ implementation.

## Build and check

From the repository root using the [terrain experiment environment](../../experiments/terrain_forecast/README.md#build), install pybind11 2.13.6 and CMake. Keep all generated files outside the checkout. For the standalone test only, use `-DSTEREO_PREVIEW_PYTHON=OFF` and omit both Python-related directory options.

```sh
build=../build-preview
cmake -S tools/stereo_preview -B "$build" -DCMAKE_BUILD_TYPE=Release \
  -DPython_EXECUTABLE="$(command -v python)" -Dpybind11_DIR="$(python -m pybind11 --cmakedir)"
cmake --build "$build"
ctest --test-dir "$build" --output-on-failure
export PYTHONPATH="$build:$PWD/experiments:$PWD/ros2_ws/src/rover_replay:$PWD/ros2_ws/src/perception"
python -c 'import _stereo_preview'
python -m pytest -q experiments/terrain_forecast/test_native.py
python -m terrain_forecast.parity run/terrain run/preview run/parity.json fit dev test high degraded ranking combined
```

Append `--verify` to recompute the parity record. This compares every disparity image and every cached tire sample. Require identical observation availability, reason, point count, and support masks. The largest allowed absolute discrepancies are 10⁻⁸ for plane coefficients, 10⁻⁶ m for height, 10⁻⁷ for cell weight and 10⁻⁶ for projected samples. These are numerical checks. Neither implementation establishes physical clearance.

Use the [many-plan observer](../../experiments/terrain_forecast/README.md#reuse-one-observation-for-many-plans) with `backend=Native()`, imported from `terrain_forecast.native`. Create the backend once, before processing frames. NumPy remains the default. The extension has no implicit substitution when unavailable.

## Compare wall-clock costs

Use a fitted motion model and both camera corrections from the [fixed panel](../../experiments/terrain_forecast/PROTOCOL.md#frozen-comparison). Each call receives an already decoded disparity frame, synchronized history and seven proposals. One call includes local identification, projection, forecasts for every action and the five target choices. Separate arms time only projection or motion. Model loading, stereo matching, network transport, simulation and logging are outside the interval.

```sh
export VECLIB_MAXIMUM_THREADS=1 OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 MKL_NUM_THREADS=1
python -m terrain_forecast.observer run/preview run/wheels/height
python -m terrain_forecast.latency measure run/terrain run/mobility/adaptive run/wheels/height run/wheels/paired run/timing
python -m terrain_forecast.latency verify run/timing
```

Use a new output folder and `--split combined` for the second stress panel. The [benchmark](../../experiments/terrain_forecast/latency.py) interleaves all seven arms in a seeded random order for each frame after 12 excluded warmups. It checks matching selections, support and prediction differences outside the timer. The output includes durations and ordering for every call. Verification recomputes percentiles and paired speed ratios from that evidence. It cannot reproduce an operating system's exact timing. A faster projection on a laptop does not establish a latency guarantee on the rover.
