# Compare two stereo motion estimates from one recording

[Camera lab](README.md) · [Sensor format](visual.md) · [Window geometry](window_review.md) · [Detector choice](../../experiments/stereo_odometry/trails/TUNING.md)

Use this offline comparison for a new fixed, rectified stereo camera. It decodes each exposure once. One reader uses full-size features and the other detects on a 5/8 view with a 750-feature budget. Both use original pixel coordinates, full-size stereo patches, the same physical calibration and the same pose and landmark optimizer. A thin match triggers a separate full-resolution attempt on the reduced path. No learned scale factor or wheel estimate enters either calculation.

## Check the build

Use the [offline Python packages](../offline/requirements.txt) with CMake 3.21 or newer, C++17 and a single-configuration generator. Build both modules from the checkout.

```bash
set -e
b="$(mktemp -d)"
for src in tools/stereo_window experiments/stereo_odometry/trails
do
    out="$b/${src##*/}"
    cmake -S "$src" -B "$out" -DCMAKE_BUILD_TYPE=Release \
        -DPython_EXECUTABLE="$(command -v python)" -Dpybind11_DIR="$(python -m pybind11 --cmakedir)"
    cmake --build "$out" --parallel 2
done
export PYTHONPATH="$b/stereo_window:$b/trails:$PWD/experiments:$PWD/ros2_ws/src/rover_replay:$PWD/ros2_ws/src/perception:$PWD/tools/rover_lab"
export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 VECLIB_MAXIMUM_THREADS=1 MKL_NUM_THREADS=1
python -m pytest -q -rs experiments/stereo_odometry/trails tools/rover_lab/test_trails_review.py
```

For the built-in synthetic example prepare an empty directory. With an existing synchronized recording, set `DATA` and `REF` to the recording and independent pose file and skip the fixture generator.

```bash
OUT="$(mktemp -d)"
DATA="$OUT/run"
REF="$DATA/reference.json"
python tools/rover_lab/make_visual_fixture.py "$DATA"
```

Use the same build throughout. Keep the independent survey separate until scoring. A scoring pass first repeats **both** readers and requires the original report to match byte for byte. The inputs include camera and recording identities, exposure bounds and the measured mount. Drive and inertial data are checked for consistency. Only the measured up vector contributes to the scoring plane.

```bash
python tools/rover_lab/trails_review.py "$DATA" "$OUT/review.json"
python tools/rover_lab/trails_review.py "$DATA" "$OUT/review.json" --verify
python tools/rover_lab/trails_review.py "$DATA" "$OUT/review.json" \
    --reference "$REF" --score "$OUT/comparison.json"
python tools/rover_lab/trails_review.py "$DATA" "$OUT/review.json" \
    --reference "$REF" --score "$OUT/comparison.json" --verify
```

Without a mount, try a standalone `rectified-stereo-v1` directory. It uses the full image. The caller must keep chassis pixels out. It cannot detect an unrecorded opportunity or give a body trajectory.

```bash
python tools/rover_lab/trails_review.py "$DATA/frames" "$OUT/optical.json" --rectified
```

## Read the evidence

* Read `agreement.reference_only` and `reduced_only` first. Each contains the **ending frame index** of a transition accepted solely by that reader. `neither` counts shared refusals. `summary` lists refusal causes, full-size retries, actual substitutions and optimization fallbacks. Clock problems and missing observations retain their reasons.
* Each optical or body increment maps the current frame into the preceding one. Compose through a connected span only. A missing interior image breaks two intervals. A restart can seed a new local estimate without reestablishing the launch frame.
* The translation and rotation differences compare accepted optical increments in metres and radians. Both solvers share a camera and can agree on an error. To assess accuracy, `methods` reports each method's uninterrupted launch prefix against the survey. Missing terminal estimates stay null. `shared` uses exactly the shorter prefix for both and is null when there is no common launch interval.
* The output cannot authorize motion or rank one method on its own. Verify calibration, compare the same physical motions and include rejected opportunities before interpreting the numbers. A survey label alone cannot establish independence.

On the 50-interval synthetic example both readers accepted every increment. The reduced path finished closer to the endpoint (10.0 vs 14.6 mm), yet had larger mean error along the path (18.6 vs 13.9 mm). Its largest increment disagreement with the reference was 29.1 mm. This example illustrates why endpoint, path and acceptance all belong in the report.
