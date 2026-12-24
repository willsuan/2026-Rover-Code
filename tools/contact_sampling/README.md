# Contact sampling for the offline dynamics fixture

Expand each simulated motor tick into the ten integrations used by [the rig](../../experiments/rover_dynamics/run.py). Inspect the contact forces used at each integration, then also save the original post-tick measurement after the forward solve. The comparison counts positive samples at either cadence and checks the first detection time. It cannot determine the instant at which a real contact begins.

Use Python 3.11, MuJoCo 3.3.7, pybind11 2.13.6, C++17, CMake 3.18 or later and NumPy. Use the development files from the installed MuJoCo Python wheel. Keep builds outside source control. From the root of the checkout with `B` pointing to an external build folder, run

```sh
cmake -S tools/contact_sampling -B "$B" -DCMAKE_BUILD_TYPE=Release \
  -DPython_EXECUTABLE="$(python -c 'import sys;print(sys.executable)')" \
  -Dpybind11_DIR="$(python -m pybind11 --cmakedir)" \
  -DMUJOCO_DIR="$(python -c 'from pathlib import Path;import mujoco;print(Path(mujoco.__file__).parent)')"
cmake --build "$B" --parallel 2
ctest --test-dir "$B" --output-on-failure
export PYTHONPATH="$B:$PWD/experiments:$PWD/ros2_ws/src/rover_replay"
python -m pytest -q -rs experiments/contact_study/test_sampling.py
```

The [binding](binding.cpp) serializes a locally constructed Python simulation model in memory. It checks the [MuJoCo API](https://mujoco.readthedocs.io/en/3.3.7/APIreference/APIfunctions.html) version and the specific fixture layout. Use only trusted models and matching integration states from this project. Arrays are copied before releasing the interpreter lock. Each plan has its own solver data. The geometry and coefficients are shared read-only across workers. The reference is deliberately serial.

* Inputs to the C++ module are the compiled fixture, its complete numeric integration state and the **already filtered** six servo setpoints for every tick. The [adapter](../../experiments/contact_study/replay.py) receives a snapshot, a rig including the queued requests and current side velocities, and proposed left/right speeds. Keep all three tied to the same branch point.
* Outputs are the 17 positions at the branch point and every 20 ms, the highest non-tire normal force at each measurement in newtons, and the corresponding geometry index. Groups of eleven readings comprise the ten integration evaluations from 0 to 18 ms and the endpoint at 20 ms. Adjacent groups can refer to the same instant at the command boundary under different requests. Count a tick once. Never sum the eleven forces as a physical impulse.
* The solver's contact force depends on the placeholder geometry, tire approximation and simulator settings. A hit here means a sampled normal force above 1 N on a non-tire contact pair. It is a research label. Zero recorded force provides no physical clearance guarantee. The module has no device, transport, middleware or actuation endpoint.

For a separate sanitizer build add `-DCMAKE_BUILD_TYPE=Debug -DCMAKE_CXX_FLAGS="-fsanitize=address,undefined -fno-omit-frame-pointer"` to the configuration and build only `--target test_sampling` before CTest. Its falling-hull fixture checks serial and parallel buffers, geometry identity and rejection paths. The Python tests exercise actual simulated drives and compare poses, forces and contact indices with the exposed scalar reference.
