#!/bin/bash
# Optional fused CPU inputs. Run from an unpacked study following compile.sh.
set -euo pipefail
umask 077
sha256sum --check --quiet SHA256SUMS
args=()
if [[ -n "${ROVER_PY_HEADERS:-}" ]]; then
    args+=("-DPython_INCLUDE_DIR:PATH=$ROVER_PY_HEADERS")
fi
cmake -S experiments/action_latents/efficient -B build/future_inputs -G Ninja \
    "${args[@]}" -DCMAKE_BUILD_TYPE=Release \
    -DPython_EXECUTABLE="$(command -v python)" \
    -Dpybind11_DIR="$(python -m pybind11 --cmakedir)"
cmake --build build/future_inputs --parallel 1
