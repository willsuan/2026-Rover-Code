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

## Inspect a passive recording

[Review](review.py) consumes the [synchronized CSV formats](../rover_dynamics/README.md#import-a-synchronized-passive-recording). A sensor-only file requires signed readings for all six wheels, yaw rate and the actual side-speed requests. The first two seconds are the history. The next two seconds supply the recorded plan. The observer checks the history before computing prediction errors against the later readings. Use a new output name. Append `--verify` to compare a fresh computation to a saved report.

```sh
d=run/monitors
python -m motion_health.example run/example
python -m motion_health.review run/mobility/adaptive "$d" run/example/nominal.csv run/example/nominal.json \
  --source synthetic --declared-initial-rest --pose run/example/pose.csv
python -m motion_health.review run/mobility/adaptive "$d" run/example/offset.csv run/example/offset.json \
  --source synthetic --declared-initial-rest --pose run/example/pose.csv
```

The [fixture](example.py) generates one independent synthetic motion with two variants of its first 100 yaw readings. It adds 0.08 rad/s in the offset file. All later measurements and the independent pose reference stay the same. The final second does not complete another four-second window. It is counted in `unused_ticks`.

For a recorded run, use `--source bench` or `--source field` and the actual file. Use `--declared-initial-rest` only if you have checked the initial resting condition by independent means. It applies to the first window only. Later windows keep an explicit limitation. Omit `--pose` if no independently observed trajectory is available. Reported endpoint and trajectory errors then stay null. Velocity discrepancies compare nominal wheel tangential rates with predicted side rates and compare yaw readings with predicted rates. They are not estimates of position error.

The review checks that the supplied motion model matches the diagnostic comparison, validates the recorded score archive and recomputes the cutoffs from the healthy calibration rows. Each window records the score, threshold and whether it was exceeded. A low score does not certify good sensors. A high score can reflect genuine changes in vehicle response. Keep instrument checks for clock mapping, drift, sign, wheel radius, signal availability, source identity and sample age independent of this score.

See the [independent comparison](RESULTS.md) before interpreting these scores. The temporal detector flagged **all** healthy sensors in the longer-actuator-lag study. A score alone cannot assign the fault to the sensors.

## Locate timing discrepancies using independent evidence

The same 100 ms delay can appear before output, in sensor delivery, or after the writer has committed a setpoint. [A controlled example](ambiguity.py) constructs three histories of a deterministic linear plant initially at rest. The recorded wheel, yaw and request CSV bytes are exactly the same. Any estimator given only those bytes must produce the same result.

```sh
e=run/clock-example
python -m motion_health.ambiguity "$e"
for cause in reading_delay writer_delay internal_delay
do
  python -m motion_health.timing "$e/values.csv" "$e/$cause.json" "$e/$cause-audit.json" --source synthetic
  python -m motion_health.review run/mobility/adaptive run/monitors "$e/values.csv" "$e/$cause-review.json" \
    --source synthetic --timing "$e/$cause.json" --declared-initial-rest
done
```

Append `--verify` to each command to compare with the saved bytes. The [clock audit](timing.py) uses [independent event brackets](../../ros2_ws/src/rover_replay/rover_replay/brackets.py) to locate the delay. Every one of the 200 delayed-reading samples falls before its assigned tick end. Sensor transport exceeds the trial bound on all 200 records. In the second history, both final-writer timestamps show excess latency on all 200 ticks. In the third, the writer and acquisition times remain within the study limits. These clocks cannot see a delay **after** first output. A separate observation of current, wheel motion or load tied to the output sequence is needed to locate it.

### Recording format

The generated `reading_delay.json` is a populated example. The closed JSON layout binds one continuous host epoch and the same four streams throughout the recording.

* `format` is `motion-clock-1`. Declare `source`, `trace` (SHA-256 of exact CSV bytes), `host` and a positive `epoch`. `zero_ns` maps CSV time zero to the host monotonic nanosecond clock. `first_sequence` identifies the first request. Each row must represent one consecutive 20 ms tick.
* `clocks` has entries for `left_apply`, `right_apply`, `wheels` and `gyro`. Each has a device ID, positive epoch, rate bound in ppm, event semantics and two or more anchors as triples of device nanoseconds, earliest simultaneous host nanoseconds and latest simultaneous host nanoseconds. Include time quantization and timestamp uncertainty. Declare `first_output` for each side and `acquisition` for each sensor. A host receipt or queue acknowledgment cannot stand in for either. The six-wheel record assumes a common sampling latch. Independent wheel clocks need separate evidence before using this layout.
* Each `ticks` entry contains `ms` from the CSV, actual host `issued_ns` and one field per stream. Each event is a four-element array of sequence, epoch, device event nanoseconds and host receipt nanoseconds. The writer must match the requested sequence. Every observed stream must move forward in sequence and device time. Use null for a missing event. A clock reset requires a new recording.
* The recorded host receipt constrains the latest possible event. The issue time constrains the earliest writer event. Compare the whole interval against the research limits. An interval that straddles a boundary is uncertain. A missing stream stays missing. An impossible time, mismatched log, wrong sequence or unbracketed event invalidates the audit.
* The example allows ±5 ms for issue phase, acquisition phase and inter-sensor skew, and 0–20 ms for delivery or application. These are investigation thresholds for a 20 ms input cadence. They do not replace the command lease, controller limits or timing qualification. The integrated review includes a separate timing summary for the 100 history ticks only. The standalone audit keeps every tick including the later recorded plan and any incomplete remainder.

Use measured timestamps and calibrated clocks. All mappings are offline and can use later clock anchors. Identity hashes show which artifacts were compared and cannot prove their physical provenance.
