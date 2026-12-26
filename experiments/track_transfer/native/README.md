# Replay many commands on a CPU

[Results](RESULTS.md) · [Protocol](PROTOCOL.md) · [Training and score instructions](../README.md) · [Uncertainty](../calibration/README.md)

This host-only reader forecasts a shortlist of possible two-second drives from one observation. It returns the motion ensemble's trajectory, the prior trajectory and seed spread for every time step. A new call always starts from its own observation. No messages, command outputs, device drivers or training code run inside a forecast. These models belong to a different vehicle. Use measurements from the installed system to test the assumptions before drawing conclusions for CU.

## Build and check

Use the same environment as the [recorded-motion run](../README.md), with a C++17 compiler and CMake. No input recording is needed for the first block. Run it in Bash from the repository root. The full offline runner also builds and exercises this extension.

```bash
set -eu
host="$(mktemp -d)"
src=experiments/track_transfer/native
cmake -S "$src" -B "$host/build" -DCMAKE_BUILD_TYPE=Release \
    -DPython_EXECUTABLE="$(command -v python)" \
    -Dpybind11_DIR="$(python -m pybind11 --cmakedir)"
cmake --build "$host/build" --parallel 2
ctest --test-dir "$host/build" --output-on-failure
export PYTHONPATH="$host/build:$PWD/experiments:$PWD/ros2_ws/src/rover_replay"
export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 VECLIB_MAXIMUM_THREADS=1 MKL_NUM_THREADS=1
python -m pytest -q "$src"
```

The next block assumes the earlier training run's `data`, `work`, `home` and `key` variables. If you ran the build above before training, restore the `PYTHONPATH` from that block. The exporter reads the frozen choice and all original numeric fits. It makes one small private file for each supported inference path, without optimizers or latent targets. Do not distribute the data or fitted parameters.

```bash
set -eu
export PYTHONPATH="$host/build:$PWD/experiments:$PWD/ros2_ws/src/rover_replay"
candidate="$host/model"
for flag in "" --verify
do
    python -m track_transfer.native.export "$work/models" "$home/selection.json" \
        "$candidate" --expected "$key" $flag
done
for flag in "" --verify
do
    python -m track_transfer.native.check "$data" "$work/models" "$home/selection.json" \
        "$candidate" "$host/parity.json" --expected "$key" $flag
done
identity=57d06d31e093a6ab0a18ef12037545ce7608316199e195b8b207d02d55395352
python -m track_transfer.native.measure "$data" "$work/models" "$home/selection.json" \
    "$candidate" "$host/timing.json" --expected "$key" \
    --parity "$host/parity.json" --identity "$identity"
```

The parity digest includes the exact numerical arrays and code identities. Build differences can change it. For a new architecture, preserve a separate parity report, check the maximum differences and sharing tests first, then use that report's identity for its own timing comparison. The numerical criteria are documented [before the comparison](PROTOCOL.md).

## Minimal usage

After exporting, the numerical reader needs Python, NumPy, the project replay utilities and the compiled binding. It does not import PyTorch. This last block verifies the teacher package, runs a synthetic all-zero input and prints shapes only. Use a trusted package identity from the matching export. Keep health, calibration, timing, mode and frame checks upstream as in [the original admission code](../recordings.py).

```bash
python - "$candidate/teacher.npz" "$key" <<'PY'
from pathlib import Path
import sys
import numpy as np
from track_transfer.native.runtime import load
identity = "57b24fbf3b17bd6303eff97a11078116c944d10e0a18ec3d9fccb6545e649d36"
reader = load(Path(sys.argv[1]), identity, sys.argv[2], "teacher", math="rational")
out = reader(np.zeros((10, 8)), np.zeros((7, 20, 2)), share=True)
assert out.updates == 20 and "torch" not in sys.modules
print(out.pose.shape, out.prior.shape, out.spread.shape)
PY
```

History columns are forward demand, turn demand, body forward and lateral rates, body yaw rate, then three gyroscope axes. Use ten completed intervals. Each plan is 1 to 20 pairs of forward and angular demands, with 100 ms nominal holds. Arrays use C-contiguous float64, with shape `[10,8]` and `[plans,steps,2]`. Units are metres, seconds and radians. Use at most 128 plans. All plans share one history. The inertial ablation ignores odometry by design. It must be selected explicitly.

## How it works

- [Physical inputs](prior.hpp) reproduce the nonlinear saturation basis, fitted transport delays and the command impulse response. Applying a linear projection to filtered features commutes with filtering the projected scalar. The clipped output never overwrites the internal filter state.
- [One residual](residual.hpp) embeds two blocks of five observations, encodes measured commands and predicts bounded rate corrections. It preserves the placement of the recurrent reset gate and hidden bias. Activation choices are explicit.
- [The ensemble](ensemble.hpp) averages **rates** before integration. It propagates each seed separately to report disagreement. Sorting equivalent command prefixes together means only the preceding path must be retained, even when the proposals arrived in a different order. The byte comparison can miss sharing between numerically equivalent inputs such as signed zeros. It cannot merge two distinct inputs. Suffixes never determine a match.
- [The adapter](binding.cpp) owns copied weights and numerical inputs. Output arrays are independent. The optional host sharing flag affects only work reuse. A prefix need not extend to 20 steps. Shorter inputs preserve earlier answers.
