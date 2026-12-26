# When a brighter match gives a worse turn

[Development decision](SELECTION.md) · [All 42 comparisons](development.csv) · [Frozen design](PROTOCOL.md)

**Keep the [existing distant estimate](../distant/README.md).** Across six development streams the new rotation fit missed both improvement thresholds. This study stopped before any new evaluation or speed measurements on 12 and 20. Both had appeared in previous work. Section 20 was also used in [earlier position and scale research](../anchors/RESULTS.md). No fresh transport result follows from their prior measurements.

## A reproducible counterexample

Filter the table to section 22 and `glare`. This is 124.74 m of recorded Devon Island pushcart travel with artificial glare added independently of the estimator. All 432 original motion intervals stayed connected. Plot the three columns below separately against the method. Lower error is better.

| Method | Applied / 70 | Horizontal RMS (m) | Horizontal endpoint (m) |
|---|---:|---:|---:|
| Joint | 15 | 0.706 | 1.248 |
| Native | 15 | 0.705 | 1.246 |
| Gain | 47 | 0.916 | 1.621 |
| Warp | 48 | 0.931 | 1.646 |
| Plane | 48 | 0.906 | 1.601 |
| Bridge | 48 | 0.906 | 1.601 |

The new [native matcher](bearing.cpp) uses 13 × 13 patches, signed stereo correlation and bidirectional temporal checks. For Plane it removes a local affine field of brightness and normalizes the remaining texture. It projects out the matching changes in the temporal derivatives. Each pass uses the current camera prediction and robustly reweights the residuals. A [bounded retry](stream.py) can span consecutive failed angle measurements. Neither source changes a camera translation or an earlier output. These changes recovered many matches. A decision based only on that count would have picked a worse navigation result.

The table retains entire connected prefixes, local chord and angle errors, and counts from the last attempted span per opportunity. Empty cells indicate unavailable metrics or missing control instrumentation. Sections 08 and 21 lose continuity near launch, so their prefix endpoints are unsuitable for comparing whole trips. No camera frames, trajectories or individual readings are included. See the [dataset credit and restrictions](PROTOCOL.md).

## Reproduce the completed development run

Use the one-worker [distant replay environment](../distant/README.md#reproduce-locally) with its original development camera and bearing artifacts. Set `root` to authorized local imagery, `prior` to exposure runs, `bearings` to the distant output directory and `work` to a new private output directory. This optional build uses CMake, C++17, Python 3.11 and pybind11.

```bash
set -e
pkg=experiments/stereo_odometry/bearing_light
s=stereo_odometry.bearing_light
cmake -S "$pkg" -B "$work/build" -DCMAKE_BUILD_TYPE=Release \
  -DPython_EXECUTABLE="$(command -v python)" -Dpybind11_DIR="$(python -m pybind11 --cmakedir)"
cmake --build "$work/build" --parallel 1
export PYTHONPATH="$work/build:$PYTHONPATH"
python -c 'import _stereo_bearing'
python -m pytest -q "$pkg"
key="$(python -c 'import hashlib,sys; print(hashlib.sha256(open(sys.argv[1],"rb").read()).hexdigest())' "$bearings/choice.json")"
for stage in capture study
do
  python -m "$s.$stage" "$root" "$prior" "$bearings" "$work/run" dev --choice "$key"
  python -m "$s.$stage" "$root" "$prior" "$bearings" "$work/run" dev --choice "$key" --verify
done
python -m "$s.development" "$root" "$prior" "$bearings" "$work/run" "$pkg/development.csv" --choice "$key" --verify
```

The capture step checks ordered image digests, exposure conditioning, prior motions and interval boundaries. Scoring verifies the motion forecasts before using survey data. The development table checks the saved scores again. Omit the final `--verify` with a fresh output path to save a local table. The prospective evaluation and timing commands in the source are unexecuted.
