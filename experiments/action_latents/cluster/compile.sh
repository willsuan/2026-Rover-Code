#!/bin/bash
# Start with an active Python environment in a private unpacked source tree.
set -euo pipefail
umask 077
sha256sum --check --quiet SHA256SUMS
include_args=()
if [[ -n "${ROVER_PY_HEADERS:-}" ]]; then
    include_args+=("-DPython_INCLUDE_DIR:PATH=$ROVER_PY_HEADERS")
fi
for name in contact_sampling stereo_preview; do
    cmake -S "tools/$name" -B "build/$name" -G Ninja \
        "${include_args[@]}" -DCMAKE_BUILD_TYPE=Release \
        -DPython_EXECUTABLE="$(command -v python)" \
        -Dpybind11_DIR="$(python -m pybind11 --cmakedir)" \
        -DMUJOCO_DIR="$(python -c 'import mujoco,pathlib;print(pathlib.Path(mujoco.__file__).parent)')"
    cmake --build "build/$name" --parallel 2
    ctest --test-dir "build/$name" --output-on-failure
done
