# Fast camera response on the CPU

[Measured performance and parity](RESULTS.md) · [Comparison protocol](PROTOCOL.md) · [Array boundary](../../experiments/visual_response/native.py) · [Frozen weights](../../experiments/visual_response/profile.py) · [Planner replay](../../experiments/camera_tracking/native_bench.py)

This optional C++17 decoder predicts how a simulated chassis responds to proposed left and right speeds. The caller supplies a single two-second history of issued requests and observed motion in 100 ms blocks. A conditioned decoder can evaluate up to 256 plans of at most 30 blocks each. The default camera tracking experiment continues to use the original numerical model. This is an offline comparison with no actuator interface.

## Why it is faster

1. For each measured history, compute the input to the GRU gates from the 48 constant columns just once for each mirrored view. Each future step then projects 14 changing features.
2. Build a prefix tree over these features. At a given step, proposals with the same parent and byte-identical input share a transition. A repeated speed after a different turn cannot share the state. The result is expanded back into the caller's original order.
3. Evaluate both views together. Use contiguous buffers, a four-row portable matrix kernel or a single-threaded BLAS. Optionally use the bounded [rational activation](../world_native/README.md) for the GRU and output layers. The application never enables fast math.

Prepared sessions own their immutable weights and the two starting states. Each forecast has separate temporary storage. The extension copies the input before releasing the Python lock. State is local to one measured history. The cache of shared transitions lives only for the current batch. This implementation allocates memory during a call and provides no hard real-time guarantee.

## Build and exercise

Use the [camera tracking environment](../../experiments/camera_tracking/README.md) and pybind11 2.13.6. No training framework is needed. From the repository root, with the experiment dependencies active, run

```sh
b="$PWD/build/response"
cmake -S tools/response_native -B "$b" -DCMAKE_BUILD_TYPE=Release \
  -DPython_EXECUTABLE="$(command -v python)" -Dpybind11_DIR="$(python -m pybind11 --cmakedir)" \
  -DRESPONSE_GEMM=BUILTIN
cmake --build "$b" --config Release
ctest --test-dir "$b" -C Release --output-on-failure
export PYTHONPATH="$b:$PWD/experiments:$PWD/ros2_ws/src/perception:$PWD/ros2_ws/src/rover_replay:${PYTHONPATH:-}"
export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1 VECLIB_MAXIMUM_THREADS=1
python -m pytest -q experiments/visual_response/test_native.py experiments/camera_tracking/test_native_bench.py
```

For a standalone header test set `-DRESPONSE_PYTHON=OFF` and skip the Python steps. Use a fresh build directory for each variant. On Apple hardware use `-DRESPONSE_GEMM=ACCELERATE` to include the framework headers. For OpenBLAS use `-DRESPONSE_GEMM=CBLAS -DBLA_VENDOR=OpenBLAS -DCMAKE_PREFIX_PATH="$prefix" -DCBLAS_INCLUDE_DIR="$prefix/include"` with a matching library and header. Check the selected backend with `python -c "import _camera_response as m; print(m.backend)"`.

Pass the selected weights into the same history and proposal interface used by the reference reader. The history and plans are validated by [window.py](../../experiments/visual_response/window.py).

```python
from visual_response import native, profile

model = native.Model(profile.load(), share=True, rational=True)
session = model.condition(history)
forecast, distinct_steps = session.evaluate(plans)
```

To measure decision cost, first reproduce the [matched reference panel](../../experiments/camera_tracking/README.md#matched-latency-on-recorded-decisions). Use the same numerical environment to check the original solver identities. Under a second implementation of NumPy or BLAS, generate a new corresponding reference panel before comparing.

```sh
r=run
backend=$(python -c "import _camera_response as m; print(m.backend)")
out="$r/response-comparison-$backend"
python -m camera_tracking.native_bench "$r/camera-tracking" "$r/camera-bench.json" "$out.json" "$out-ms.json"
python -m camera_tracking.native_bench "$r/camera-tracking" "$r/camera-bench.json" "$out.json" "$out-ms-repeat.json" --verify
```

The numerical comparison and timings are separate files. An exact repeat checks every selected path, proposal identity and discrepancy record, excluding wall time. Rebuilding with another compiler or numerical library may change rounding. Recheck the difference thresholds and downstream choices on that build.
