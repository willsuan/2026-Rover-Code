# After the warning

[Detector](../../../../experiments/swept_clearance/WARNING_RESULTS.md) · [All outcomes](../../../../experiments/swept_clearance/STOP_RESULTS.md) · [Delay grid](../../../../experiments/swept_clearance/evidence/delay_profile.csv)

Two examples illustrate why a monitor that forecasts contact needs its own evaluation before it can influence driving. Compare the original requests on the left and a permanent zero request on the right. Every simulated observation, motor queue, contact and mechanical state is identical through the intervention. The subsequent dynamics are solved again from the original drive. No live actions, emergency braking or resumption occur.

The examples were selected after scoring. The broader [independent comparison](../../../../experiments/swept_clearance/STOP_RESULTS.md#independent-block-d) is the basis for keeping this monitor passive.

## What to look for

1. On **Rear suspension**, press **Original strike**. At 3.802 s the original rear right link touches the block. Replacing the requests at 3.400 s gives a strike-free replay. The body still travels 148 mm from that instant and both drives finish short. Choose +200 ms. The altered run now strikes at 3.816 s. The 20 ms pose grid alone would miss both exact impact times.
2. On **Front suspension**, jump to **Cut strike**. The zero request at 2.400 s changes the filtered targets at 2.520 and 2.560 s. It changes the turn too. The first strike reaches 5.64 N at 3.558 s. The original drive clears the step, finishing about 32 mm from the goal.
3. Compare **Paths**, **Follow** and **Cutaway**. The latter hides a near wheel and marks the first impact at its recorded world position. Toggle **Physics shapes** to see the simulator geometry. Pose rows are interpolated for display. The clock on the motion table is the most recent 20 ms sample. Request rows apply from the start of each interval. There is no next request at the last pose.
4. Select **Step y +15 mm** on the second road and keep a 2 ms solve. Among the extra reaction delays, only +80 to +440 ms produce strikes. Use the row of cells or the ±20 ms buttons to look up each result. The scan covers 2 roads, 11 settings, 3 integration steps and 31 cut times, plus each uncut reference. These controls change the measurement table only. The interactive 3D replay uses the nominal 2 ms solver and four registered delays.

A strike here is a non-tire contact with normal force above 1 N. The path uses 411 rigid-body samples spaced by 20 ms. The detector is called every 200 ms. It projects motion 600 ms ahead from the available velocity, pose and estimated boxes. The renderer uses the simulated obstacle shapes for inspection. Neither the detector nor the forecaster can see the recorded outcomes.

## Reproduce

Start with Python 3.11 and the [offline requirements](../../../offline/requirements.txt), CMake, a C++17 compiler, Node 22 or later, npm and a local browser supported by [the tests](../../tests/browser.mjs). Use the original [B/129](../../../../experiments/swept_clearance/B129.json) and [D/172](../../../../experiments/swept_clearance/D172.json) fixtures included in the repository. No large model, data download or training run is needed. In Bash from the repository root run

```bash
set -e
work="$(mktemp -d)"
cmake -S experiments/swept_clearance -B "$work/build" \
    -DCMAKE_BUILD_TYPE=Release -DPython_EXECUTABLE="$(command -v python)" \
    -Dpybind11_DIR="$(python -m pybind11 --cmakedir)"
cmake --build "$work/build" --parallel 2
export PYTHONPATH="$work/build:$PWD/experiments:$PWD/tools:$PWD/ros2_ws/src/rover_replay:$PWD/ros2_ws/src/perception"
export VECLIB_MAXIMUM_THREADS=1 OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 MKL_NUM_THREADS=1
python -m pytest -q -rs tools/drive_review/test_stopping.py
python -m drive_review.stopping "$work/scenes.json"
python -m drive_review.stopping "$work/scenes.json" --verify
cd tools/drive_review
npm ci
npm run check
npm run stops:build -- "$work/scenes.json" build/stops.html
npm run stops:test
```

Open `build/stops.html` directly in a current browser with WebGL 2 and native gzip decompression. It works offline. Choose **Watch cut** for the short version. Escape restores the exact review time. For a silent MP4, install FFmpeg with x264 and use a fresh output name.

```bash
npm run film:render -- build/stops.html build/stopping.mp4 --width 1920
```

The fixture replay requires the exact original simulation fingerprints. The raw JSON for the viewer has SHA-256 `eb437a6041c5ffa6750f7400802140f28964aedcf9ca5df463caa770127b548b`. Each branch is checked before bundling. If an alternate simulator or machine disagrees, preserve the new evidence separately and inspect the discrepancy before using the film. The renderer retains the simulation label.
