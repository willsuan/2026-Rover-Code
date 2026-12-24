# Corridor footprint checks

A C++17 implementation of the local clearance and coverage calculation in [surface.py](../../experiments/corridor_study/surface.py). Each path contains camera-relative x, y, cosine and sine in double precision. Project all twelve nominal points. Compare with distances to currently marked cells and local measurement support. Some study arms additionally sample the leading and trailing tire edges.

The C++ path requires contiguous, aligned arrays. Images and returned distances are float32. A bilinear lookup rounds sample coordinates to the same 1/32-cell table as the OpenCV path. The reference and native interpolation or reduction order may differ by a few float32 rounding units. The benchmark fails on any change in scheduled commands or route selection.

## Build locally

Use the same Python and pybind11 environment as [stereo projection](../stereo_preview/README.md).

```sh
cmake -S tools/corridor_sweep -B build/corridor -DCMAKE_BUILD_TYPE=Release \
  -DPython_EXECUTABLE="$(command -v python)" -Dpybind11_DIR="$(python -m pybind11 --cmakedir)"
cmake --build build/corridor --parallel 2
ctest --test-dir build/corridor --output-on-failure
export PYTHONPATH="$PWD/build/corridor:$PYTHONPATH"
python -m pytest -q experiments/corridor_study
```

To check the arithmetic core independently on Clang, configure a separate debug build with `-DCORRIDOR_SWEEP_PYTHON=OFF` and `-DCMAKE_CXX_FLAGS="-fsanitize=address,undefined -fno-omit-frame-pointer"`. Build and run CTest there. The Python tests also exercise incorrect strides, alignment, shapes and non-finite values.

This code compares sampled planar footprints to a static projection. It has no connection to vehicle control and cannot determine that an approach is physically clear.
