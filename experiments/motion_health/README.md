# Consistency of a two-second sensor history

Can recent wheel and gyro measurements be trusted as inputs to the [motion forecast](../rover_dynamics/README.md)? A [paired experiment](PROTOCOL.md) tests whether discrepancies can be recognized without seeing what happened next. This component reports a score per history and never authorizes motion. It cannot recover a lost timestamp or detect every fault from signal values alone.

## Reproduce

Use the mobility experiment environment with Python 3.11, MuJoCo 3.3.7, NumPy 1.26.4 and PyTorch 2.8.0. The fixed training and development drives and the adaptive prior come from the [mobility comparison](../rover_dynamics/PROTOCOL.md#final-panel-fixed-before-evaluation). Use a new folder for every model. PyTorch is necessary only for fitting and training tests.

```sh
export PYTHONPATH="$PWD/experiments:$PWD/ros2_ws/src/rover_replay"
export VECLIB_MAXIMUM_THREADS=1 OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 MKL_NUM_THREADS=1
python -m pytest -q experiments/motion_health
for spec in calibration:3072 test:4096 reference:768 lag:768 slippery:768 curbs:768 compound:768
do
  part="${spec%:*}"
  python -m rover_dynamics.episodes "run/health/$part" "$part" "${spec#*:}" --seed 394627
done
d=run/monitors
python -m motion_health.train run/drives "$d/temporal" --kind temporal --width 32 --epochs 50
python -m motion_health.train run/drives "$d/pointwise" --kind pointwise --width 32 --epochs 50
python -m motion_health.train run/drives "$d/hard" --kind temporal --width 32 --epochs 50 --hard 0.15
python -m motion_health.evaluate run/drives run/health run/mobility/adaptive "$d" "$d/score"
python -m motion_health.evaluate run/drives run/health run/mobility/adaptive "$d" "$d/score" --verify
```

Append `--verify` to each generation command to recompute the simulations. The final evaluation reads all training and evaluation manifests, checks generator and simulator consistency and requires a different seed for the new data. It checks all training records, development selections, shared statistical predictors and the identity of the motion training set. It recomputes the same aggregate report and raw score archive.

[Signal generation](signals.py) extracts previous actions and the first 101 samples of the high-rate recording, including the initial condition. The selected observation ends at the two-second boundary. The later plan and measured positions enter only the [consequence calculation](evaluate.py). A test changes the whole planned action sequence and the measured future paths without changing a single diagnostic decision.

**Assumptions.** Simulated yaw rate is a sampled rate about the vertical. Wheel rates are synchronized, signed and measured independently. Requests are target side speeds, not duty or PWM. A held value in the frozen intervention is perturbed by nominal measurement noise. An exact duplicate-packet check is a separate transport test. The present observer assumes each two-second history began from rest. Different timing, calibration, control semantics, loads or initial conditions change the score distribution.
