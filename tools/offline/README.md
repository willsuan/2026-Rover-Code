# Check a local copy

Run from the repository root in a fresh environment. The checks generate small fixtures, read local files and build host tools. No rover access, running ROS graph, display, GPU, training job, external dataset or model download is required for the default tests. Installing dependencies for the first time needs package access. Keep the environment and the output outside the checkout.

## Short laptop check

Use CPython 3.11. A successful check writes `report.json`, the test log and a JUnit XML file. The example creates a new directory for every run. A repeated run cannot overwrite earlier evidence.

```sh
work="$(mktemp -d)"
python3.11 -m venv "$work/env"
. "$work/env/bin/activate"
python -m pip install -r tools/offline/smoke.txt
python -I -B tools/offline/check.py smoke "$work/short"
python -I -B tools/offline/check.py audit "$work/short"
```

This covers basic replay, expiry, direction checks, rates, inert site evidence, post images, bag import, paired clocks, single-view projection and archive validation. No ML runtime or physics package is installed. Any skipped test fails the short check.

## Full local check

Use the same shell and environment with a C++17 compiler and CMake 3.21 or later. Use a single-configuration generator such as Unix Makefiles or Ninja. The pipe timing fixtures require a POSIX host. On Linux use the CPU build of PyTorch 2.8.0 if appropriate to avoid a large GPU runtime download. The code tests on CPU.

```sh
python -m pip install -r tools/offline/requirements.txt
python -I -B tools/offline/check.py full "$work/full" --jobs 3
python -I -B tools/offline/check.py audit "$work/full"
```

* The umbrella [CMake project](CMakeLists.txt) builds the required extensions, including the numerical world model, [recorded motion ensemble](../../experiments/track_transfer/native/), [suspension sweep](../../experiments/swept_clearance/README.md), [stereo prediction](../../experiments/stereo_mapping/cpu/), [surface visibility](../../experiments/stereo_mapping/surfaces/), [window optimizer](../stereo_window/README.md), action forecast, survey, geometry, contact and lease experiments. The runner requires the named C++ tests and imports each extension from this build. No older extension may satisfy the check. The response backend defaults to its portable matrix routine.
* The Python run includes [replay](../../ros2_ws/src/rover_replay/README.md), [the lab](../rover_lab/README.md), [drive review export](../drive_review/README.md), every experiment and the runner itself. For real public motion inputs, add `--tables /path/to/drive` to `full` and supply [the six original files](../../experiments/rover_world/PROTOCOL.md). The reader accepts only the expected byte digests. Without them six table cases skip.
* Only the generated ROS action, instrument codec and navigation module may also skip. Run them separately below. An unexpected skip, nonzero exit or changed source revision prevents the success report. A dirty checkout is marked explicitly. Use a clean commit to attribute results.
* `audit` recalculates the counts from the XML and checks the saved log hashes. It does not rerun the tests, prove physical performance, authenticate a source or verify the operator's hardware. Keep workstation logs local. They can contain absolute paths. For a second calculation choose a different directory and run the original command.
* The source tree is loaded on the child Python path, with the BLAS, Accelerate and OpenMP thread limits set to one. The [camera timing check](../../experiments/study_io/CAMERA.md) checks OpenCV separately. Keep a separate ROS environment. An incompatible NumPy version or a globally sourced ROS workspace can otherwise change native or Python behavior.

For dataset replication, use the specific study protocol. Some earlier training experiments used NumPy 2.2.6. The full test environment targets the current replay path with NumPy 1.26.4. The test suite exercises short fixtures and model math. It does not retrain every model or run hours of host timing.

## Generated ROS types and process launch

Use a fresh shell with the team's ROS 2 Humble dependencies including Nav2 messages, robot_localization, the ROS interface generators and the four selected package dependencies. Keep the laptop wheels out of that environment. Run from the repository root with a new output folder. The test launch runs a fixed offline Python process, and the action checks construct messages without starting a node.

```sh
ws="$(mktemp -d)"
src="$PWD/ros2_ws/src"
colcon --log-base "$ws/log" build --base-paths "$src" \
  --packages-select rover_interfaces perception rover_replay rover_bringup \
  --build-base "$ws/build" --install-base "$ws/install" --cmake-args -DBUILD_TESTING=ON
. "$ws/install/setup.sh"
PYTEST_DISABLE_PLUGIN_AUTOLOAD=1 python -B -m pytest -rs -q -p no:cacheprovider \
  "$src/rover_replay/test/test_nav_codec.py" \
  "$src/rover_replay/test/test_exchange.py::test_generated_action" \
  "$src/rover_replay/test/test_instrument_exchange.py::test_codec" \
  "$src/rover_interfaces/test/test_cdr.py" \
  "$src/perception/test/test_yolo_publication.py" \
  "$src/rover_bringup/test/test_replay_launch.py"
ctest --test-dir "$ws/build/rover_interfaces" --output-on-failure
```

With CMake 4 and older ROS packages, the local build used `-DCMAKE_POLICY_VERSION_MINIMUM=3.5` after `-DBUILD_TESTING=ON`. Check the generated type tests for skips. The CTest serialization target overlaps the explicit Python codec checks. Do not add their counts together. This test does not measure live delivery, command expiry on an MCU, independent stopping, clock synchronization, camera behavior or integration with the field graph.
