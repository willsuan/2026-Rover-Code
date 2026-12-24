# Sparse stereo elimination

[Study and acceptance limits](../../experiments/stereo_odometry/window/PERFORMANCE.md) · [Compare a recording](../rover_lab/window_review.md) · [Full offline build](../offline/README.md)

This optional single-threaded C++17 extension implements one linearized step of the rolling stereo estimator. The Python version is the reference. Compile without fast math. Invalid landmarks and singular geometry remain failures. The adapter requires aligned C-contiguous arrays of the stated types without implicit conversion. The problem copies the measurement and index arrays. Poses and points are borrowed only for one synchronous calculation. Keep the underlying memory unchanged until the call returns.

## Standalone build

Run in the Python environment used for the [offline tests](../offline/requirements.txt). With CMake 3.16 or newer and a single-configuration generator, use

```sh
b="$(mktemp -d)"
cmake -S tools/stereo_window -B "$b" -DCMAKE_BUILD_TYPE=Release \
    -DPython_EXECUTABLE="$(command -v python)" -Dpybind11_DIR="$(python -m pybind11 --cmakedir)"
cmake --build "$b" --parallel 2
ctest --test-dir "$b" --output-on-failure
export PYTHONPATH="$b:$PWD/experiments:$PWD/ros2_ws/src/rover_replay:$PWD/ros2_ws/src/perception:$PWD/tools/rover_lab"
python -m pytest -q -rs experiments/stereo_odometry/window tools/rover_lab/test_window_review.py
```

Set `-DSTEREO_WINDOW_PYTHON=OFF` to check the numerical kernel without Python. Use a separate build directory with `-DCMAKE_BUILD_TYPE=Debug` and `-DCMAKE_CXX_FLAGS="-fsanitize=address,undefined -fno-omit-frame-pointer"` where available for instrumentation.

## Computation

The first camera fixes the coordinate system. Up to six other views each contribute six increments, translation then rotation. Each landmark has three independent coordinates. A measurement gives left horizontal and vertical image coordinates and an optional horizontal disparity. Units must be metres and pixels. Missing disparity is a NaN in column three. Coordinates and camera indices are validated before use.

Group the observations once by landmark. Each 3 × 3 point block `B` becomes `L Lᵀ` after regularization. Apply the triangular solve to the point right-hand side `v` and only those point-camera cross blocks `C` that are nonzero. Subtract `(L⁻¹ C)ᵀ (L⁻¹ C)` and `(L⁻¹ C)ᵀ (L⁻¹ v)` from the camera equations. After the unchanged Python condition check and pose solve, recover one point update at a time by reverse substitution. The driver retains the convergence bound, robust weights, relative-pose checks and rejections.

There are hard limits of 18,000 landmarks and 36,000 observations, allowing six intervals of 3,000 correspondences. The frozen experiment uses a lower requested feature budget of 1,150 and four intervals. Use [the audit](../../experiments/stereo_odometry/window/native_audit.py) on the same build and rig before trusting a port. The extension receives no survey or command information and cannot drive the rover.
