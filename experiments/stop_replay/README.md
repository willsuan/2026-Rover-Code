# Delayed contact replay

A small regression for the [progress experiment](../progress_study/RESULTS.md). Keep the whole original drive and compare four changes to its commands. The fixture preserves the two actuator delays, filtering, initial two seconds of stationary history after settling, and the pose noise used to reconstruct the warnings. The drive comes from the rolling tracker on **higher course 4, seed 735821**. This is an intentionally selected failure in a synthetic world.

## Fast path

From the repository root with Python 3.11, NumPy 1.26.4, MuJoCo 3.3.7 and pytest available, run

```sh
export PYTHONPATH="$PWD/experiments:$PWD/ros2_ws/src/rover_replay"
python -m stop_replay.demonstrate
python -m pytest -q experiments/stop_replay
```

No ROS graph, native planner, camera, trained policy directory or training data is required. The [small recording](higher-4.json) stores the 82 pairs of side requests, scene, motor draws, reference parameters, measurement deviations and identities of the five traces. `demonstrate` recomputes the two alarms only on the original commands. Each intervention then sets the remaining requests to zero, maintains the actuator queues and simulates to 8.2 s. Each row reports the starting time of the first qualifying solve, the next sampled indication and the world coordinates of the strongest contact. Zero demand is a velocity-servo request under a torque limit. The vehicle can coast or slip.

`demonstrate --verify` additionally compares exact joint and peak force bytes for every trace. Platform and solver changes can affect this test. The general tests check independent instrumentation, branch equivalence and the physical sequence instead of assuming identical bytes across platforms. To check the recorded inputs against the full [archive](../progress_study/README.md) use its environment and run `python -m stop_replay.extract "$R" experiments/stop_replay/higher-4.json --verify`. The latter needs the progress drives, calibrated cutoffs and intervention results.

## Sensitivity

```sh
for step in 1 2 4
do
  python -m stop_replay.sensitivity "$R/stop-$step.json" "$step"
  python -m stop_replay.sensitivity "$R/stop-$step.json" "$step" --verify
done
```

Hold the **recorded action tape** constant in all variants. This is an open-loop sensitivity study. The planner and warning thresholds stay out of this comparison. Repeat the original and vary the zero request one 20 ms control tick at a time, 3.80 through 5.80 s inclusive. Fork the solver data and queues. Verify the unchanged portion against a full-length drive for every cut. Each event records the earliest time, including events already present in the shared prefix. Peak after the cut and endpoint drift are separate measurements.

Use the three integration steps and four [contact regimes](../rover_dynamics/convergence.py). Also vary one property of the baseline at a time in each direction. Perturb the first step height by 5 mm, lateral position by 15 mm or friction by 0.1. Vary payload by 2 kg, torque by 2 N·m, both actuator delays by 20 ms, or both response times by 10%. These values test the mechanism. They have no interpretation as frequencies of real conditions. No USB, CAN, ROS publications or device requests are involved.

[Measured sensitivity and limits of this example](RESULTS.md)
