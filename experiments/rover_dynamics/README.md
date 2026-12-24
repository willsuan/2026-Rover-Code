# Six-wheel mobility laboratory

This independent contact simulator reuses the team's **placeholder** geometry. Its purpose is to test assumptions about turning, response delay, load transfer and control performance before using a rover. It has no actuator, radio, motor bus or ROS endpoint.

## What came from the team

[The parameter snapshot](placeholder.json) preserves the joint tree, axes, damping, limits, centre of mass, inertia tensors, wheel size and rocker differential from `sim-dev` at `9cb190e44cbf6a16f991964972748a74277fcf3a`. The original model is generated from `tools/rover_cad/placeholder_export`. These are design inputs, **not surveyed vehicle measurements**.

* A free base, two rockers, two bogies and six independent wheels give 16 velocity degrees of freedom. The placeholder has a mass of 36.9693 kg, wheel radius of 0.14 m, wheel width of 0.09 m and track of 0.93 m. The left and right pivot offsets differ slightly.
* A fixed tendon represents right rocker angle plus the scaled left angle. A force-limited spring and damper couple them, with a separate backup spring at each pivot. The [MuJoCo actuator model](https://mujoco.readthedocs.io/en/3.3.7/XMLreference.html#actuator-general) implements the same algebraic force law as `simulation/src/RockerDifferential.cc`. A test checks stiffness, sign, damping and saturation independently of contact.
* Collisions use cylindrical wheels, a simplified hull and linkage capsules. Self-collisions are excluded. The optional payload, torque limits, sensor availability, servo type, gain, lag, delay, contact compliance and terrain patches are experimental assumptions. The rigid-ground model does not describe deformable soil or tread wear. The two side requests drive four logical groups, with a shared target for the front and middle on each side. Each wheel has its own simulated velocity servo and contact load. This does not reproduce electrical current sharing.
* The commands here are requested side speeds in m/s. Converting to virtual setpoints uses the placeholder radius. Do not treat controller duty as m/s. Zero demand leaves the virtual velocity servo active. It does not simulate a power disconnect.

## Reproduce

Use Python 3.11, NumPy 1.26.4, MuJoCo 3.3.7 and pytest. From the repository root, in a separate environment, set the search path and run the study. No display server or training runtime is needed.

```sh
export PYTHONPATH="$PWD/experiments:$PWD/ros2_ws/src/rover_replay"
python -m pytest -q experiments/rover_dynamics
python -m rover_dynamics.convergence run/solver.json
python -m rover_dynamics.convergence run/solver.json --verify
```

To audit the transform from the original files, read the pinned blobs from Git without checking out a separate branch. The extractor validates both hashes before parsing and compares the encoded snapshot to the reviewed digest.

```sh
mkdir -p run
git show 9cb190e4:ros2_ws/src/rover_description/urdf/rover.urdf >run/chassis.urdf
git show 9cb190e4:ros2_ws/src/simulation/urdf/rover_gazebo.xacro >run/additions.xacro
python -m rover_dynamics.snapshot run/chassis.urdf run/additions.xacro
```

## Time and units

[The simulator](run.py) settles for 1.2 seconds and checks that all six tires carry load. Each side request is held for 20 ms. At the end of a tick, the logger recomputes forces at the integrated state, projects the floating base onto its horizontal heading and records independent ground motion, six wheel rates, four suspension angles, tilt, joint torque and contact loads. Raw state arrays include the initial state. Index `i + 1` follows command `i`. The velocity-only `Trace.as_csv()` adapter matches the [drive identification contract](../../ros2_ws/src/rover_replay/README.md#drive-model-and-identification). It omits lateral velocity and is unsuitable for estimating lateral skid by itself.

## Numerical checks

The [solver study](convergence.py) compares nine fixed seven-second sequences at 1, 2 and 4 ms using four contact variants, 108 runs in total. Each sequence has 5.6 s of demand followed by 1.4 s of zero request. Peak discrepancies below use every 20 ms state, with each trial's starting translation and heading subtracted. The complete score file was reproduced byte for byte on the same machine.

| Contact variant | Max translation, 2 vs 1 ms | Max yaw, 2 vs 1 ms | Max translation vs default at 2 ms | Max yaw vs default at 2 ms |
| --- | ---: | ---: | ---: | ---: |
| Cylinder, default solver | 0.99 mm | 0.00099 rad | — | — |
| Cylinder, alternative compliance | 1.33 mm | 0.00066 rad | 7.91 cm | 0.080 rad |
| Sphere proxy | 3.72 mm | 0.00366 rad | 25.39 cm | 0.236 rad |
| Stiff contact diagnostic | 101.28 mm | 0.13891 rad | 140.53 cm | 1.349 rad |

The first stiff trial created large [contact oscillations](https://mujoco.readthedocs.io/en/3.3.7/modeling.html#unstable-behavior). The standard deviation of summed tire load divided by its mean was 0.50 in steady pivoting. The default solver was selected for repeatability under step refinement, stable load and limited settling displacement on this fixture. The other settings deliberately expose model sensitivity. Numerical agreement within one contact law cannot identify the correct friction law.

On the 75 mm one-sided curb, coupling the rockers reduced peak absolute angle sum from 2.315° to 0.037° and peak base tilt from 4.99° to 4.39°. On flat ground a 0.42 m/s counter-rotation in each direction produced about 2.45 radians over the full trial. A no-slip model integrating the requested speeds predicts 5.06 radians. Use independent, timestamped pose and encoder measurements to check this discrepancy on the actual vehicle.

All forces are snapshots at 50 Hz. A load under 1 N is a diagnostic sample. It cannot by itself establish wheel lift, missed impacts, stopping distance or a safe terrain limit.

## Generate training and evaluation drives

[episodes.py](episodes.py) constructs a separate set of five-second simulations. The default run has 46,080 traces for a total of 64 simulated hours. It samples all 250 command ticks and 251 states per drive, including the initial state. A two-second prefix gives recent measurements, two seconds give the intended side speeds for prediction, and one second at zero request measures residual motion. New actions may start every 100 ms. Each simulation starts with a fresh settling period.

```sh
for spec in fit:32768 dev:2048 calibration:2048 test:4096 reference:1024 lag:1024 slippery:1024 curbs:1024 compound:1024
do
  part="${spec%:*}"
  count="${spec#*:}"
  python -m rover_dynamics.episodes "run/drives/$part" "$part" "$count"
done
```

The generator writes immutable 64-episode archives with their model draws and numeric digests. Rerun the same command after interruption to resume from complete chunks. Add `--verify` to resimulate all drives and compare them with the saved bytes in the same environment. Each manifest records simulator, NumPy, source file hashes and the originating team model revision. A warning from the simulator or an invalid initial state stops generation and identifies the episode. No episode is silently redrawn.

Fit, development, error calibration and test use disjoint random streams. Command and terrain are drawn independently. The generator mixes curves, reversals, pivots, stationary histories, constant plans and changing requests. Surfaces include flat ground and unilateral raised patches. Contact varies between the two compliant cylinder settings and the sphere approximation studied above. A repeat of the same zero, straight or pivot command across traces is intentional.

| Parameter | Ordinary draws | Stress intervention |
| --- | --- | --- |
| Upstream command delay per side | 0–4 ticks | 6–9 ticks |
| Command response time | 35–170 ms | 210–330 ms |
| Ground and patch friction | 0.27–1.10 | 0.12–0.225 |
| Patch height when present | 18–68 mm | 80–125 mm |
| Added payload | 0–14 kg | Unchanged |
| Four group gains | 0.93–1.07 | Unchanged |

Stress sets use a **paired** design. For every index, `reference` approaches a raised patch. The other four rolls repeat its commands, motor gains, geometry, payload and collision representation. `lag` changes delay and response together, `slippery` changes friction, `curbs` changes the heights, and `compound` changes all three. Do not pool these five rollouts as independent vehicles. They can isolate interventions on a simulator. They cannot determine actual material properties.

Each compressed NumPy chunk includes six signed encoder rates, pose, body velocity and heading rate, suspension angles, tilt, normal forces, non-tire contact flags and the side requests. Ground truth, solver settings and the chosen parameter draws are for diagnosis. Future measurements, future pose, hidden physics parameters and split identifiers must stay out of the forecast input.

## Import a synchronized passive recording

[recording.py](recording.py) reads the same 50 Hz CSV as the existing [identification tool](../../ros2_ws/src/rover_replay/rover_replay/identification.py). For this experiment each group of five ticks must have constant left/right requests, including the recorded history. Keep other data for a separate cadence analysis. Neither resampling nor silently dropping intermediate requests preserves the dynamics.

```python
from pathlib import Path
from rover_dynamics.recording import import_capture

record = import_capture(
    Path("trace.csv").read_bytes(),
    source="bench",
    pose=Path("pose.csv").read_bytes(),
)
query = record.query
```

The CSV time names the **start** of the command tick. The six signed rates, external speed and external yaw rate in its row are measured at tick end. Supply synchronized, independently observed yaw rate. Estimated or requested velocity is not an independent measurement. Do not insert zero encoder values when sensing is absent. The source classification is a caller declaration, not proof of physical origin.

If no independent external speed is available, use the sensor-only header below. The timestamps and command semantics are the same. The last column is an independently measured, aligned yaw rate in rad/s. Verify the sensor frame and compensate its mounting orientation before export. A raw sensor-axis rate on a tilted body can differ from heading rate. The adapter does not estimate this transform.

```csv
ms,left_request_mps,right_request_mps,left_front_radps,left_middle_radps,left_rear_radps,right_front_radps,right_middle_radps,right_rear_radps,gyro_radps
```

The optional sidecar has the exact header `end_ms,x_m,y_m,yaw_rad`. Each row is a local planar reference pose at the corresponding tick's end, exactly 20 ms after the CSV time. The parser requires one row per tick including any final remainder. It checks discontinuities and unwraps yaw before taking differences. The forecast starts at the boundary after 100 ticks of history. The first predicted state is 100 ms later. The reference is transformed to the body frame at the boundary. Omitting the sidecar keeps encoder and yaw-rate evaluation available and leaves `path` absent. Integrating a forward speed cannot recover independent lateral slip.

Each full four-second window contains two seconds of observed requests, encoders and yaw rates, followed by two seconds of requested actions. Windows do not overlap. Any incomplete trailing ticks are counted. [Observation construction](observations.py) and the prediction API keep future sensor results and all pose labels separate. Splitting complete sessions by date, surface and load before fitting remains necessary. Neither a matching timestamp nor a good synthetic score establishes a calibrated clock or reliable hardware.

## Evaluation

See [measured forecast errors and failure modes](RESULTS.md) and the [frozen comparison](PROTOCOL.md). The adaptive predictor supplies a motion prior for [paired stereo experiments](../terrain_forecast/README.md). Its performance degrades with obstacles, low traction and unmodeled lag. There is no active control integration.
