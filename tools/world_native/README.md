# CPU replay of the compact motion network

[The experiment](../../experiments/rover_world/README.md) exports one network with 32 hidden units and 23 features. The header implements the entire open-loop computation over 40 commands, including both calibrated response curves, the recurrent network, the output head and continuous SE(2) integration. No runtime framework, allocator or thread pool is needed by the C++ kernel. The optional Python adapter copies a batch and returns two numeric arrays. It snapshots the model once and releases the interpreter lock during prediction.

The header has **no command interface**. It does not check obstacles, plan legality, stopping distances or actual processor deadlines. A low prediction latency cannot compensate for late motor updates.

## Build and check

From the repository root, use CMake 3.16 or newer and a C++17 compiler. For standalone use set `-DROVER_WORLD_PYTHON=OFF` and omit the Python flags. For the adapter use the [experiment environment](../../experiments/rover_world/README.md#run-locally) with pybind11 2.13.6 and the same interpreter at build and replay time. The commands assume a single-configuration generator.

```sh
b=build/motion
cmake -S tools/world_native -B "$b" -DCMAKE_BUILD_TYPE=Release \
  -Dpybind11_DIR="$(python -m pybind11 --cmakedir)" \
  -DPython_EXECUTABLE="$(command -v python)"
cmake --build "$b" --parallel 2
(cd "$b" && ctest --output-on-failure)
export PYTHONPATH="$PWD/$b:$PYTHONPATH"
python -m pytest -q experiments/rover_world/test_native.py
python -m rover_world.benchmark "$DRIVE_TABLES" run/field/student run/cpu --repeats 1200
```

```python
from rover_world.native import Compact
from rover_world.predict import Model

# Reuse a single snapshot for multiple calls.
cpu = Compact(Model.load("run/field/student"), rational=True)
pose, wheel = cpu.rollout(name, query)
```

A batch of 1–4,096 queries uses one fitted recording context. Each has two initial wheel rates and 40 pairs of left/right wheel requests in rad/s. `pose` has shape `(B,40,3)` in metres and radians, starting 50 ms after the initial state. `wheel` has shape `(B,40,2)` and uses rad/s at the input ticks, including time zero. The low-level NumPy reference returns normalized encoder estimates. The benchmark explicitly reverses its scaling before comparison.

`Standard` uses the platform hyperbolic tangent. `Rational` evaluates an odd [7/6] Padé approximation on half the bounded argument, then uses the double-angle identity to combine the ratios before division. It is opt-in. The C++ test compares 2,400,001 inputs to double precision with a 3 × 10⁻⁷ absolute error limit. No fast-math flags are needed. Run the full parity check for the actual weights and platform before enabling this variant.

## Host measurements

Apple M4, arm64, AppleClang 21 release build, Python 3.11, NumPy 1.26.4, single math library worker. An independent timing capture was active. For each batch size, interleave the three engines in random order on the same data. Rotate across all six recordings with 12 warmups and 1,200 measured batches per engine. Include copies, input validation and output allocation. Exclude loading, training, plan generation and planner scoring. A single process invokes one engine at a time.

| Plans per batch | NumPy median ms | Standard median ms | Rational median ms | Rational p99 ms | Median paired speedup vs NumPy |
| ---: | ---: | ---: | ---: | ---: | ---: |
| 1 | 0.4091 | 0.0307 | 0.0171 | 0.0216 | 23.91× |
| 16 | 1.0210 | 0.4698 | 0.2539 | 0.2690 | 4.02× |
| 64 | 2.4269 | 1.8534 | 1.0133 | 1.1374 | 2.38× |
| 256 | 8.8701 | 7.3629 | 4.0436 | 4.1767 | 2.19× |

Across 3,204 windows (128,160 predicted states), neither native variant differed from the [NumPy reference](../../experiments/rover_world/predict.py) by more than 1.75 × 10⁻⁶ m per coordinate, 1.59 × 10⁻⁶ rad or 5.62 × 10⁻⁶ rad/s per wheel. This is numerical agreement. [Measured forecasting errors](../../experiments/rover_world/RESULTS.md) are much larger. The original trial archive has SHA-256 `caa260f7e621a0be828b728b560905ae372a4365ffbac05c4f465a4c9eae9433`. A fresh timing run will produce different values. Measure again on the intended rover computer under camera and control load.
