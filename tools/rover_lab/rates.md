# Inspect a synchronized drive capture

[What the observer learned](../../experiments/wheel_localization/RESULTS.md) · [Direction checks](../../experiments/wheel_localization/POLARITY.md) · [Input checks](../../ros2_ws/src/rover_replay/rover_replay/rate_stream.py)

This offline reader accepts **one recording** and writes estimates in the initial body frame. It has no motor, CAN, DDS or radio interface. It continues scoring after a direction contradiction to retain the failure for review. Under no circumstances should these diagnostics authorize a drive or infer arrival.

## Exercise the worst miss

Use the Python 3.11 and NumPy environment from the [wheel study](../../experiments/wheel_localization/README.md). Only the example generator needs MuJoCo 3.3.7. The reader and scorer also work without ROS.

```sh
export PYTHONPATH="$PWD/experiments:$PWD/ros2_ws/src/rover_replay"
d=run/drift-357
python -m wheel_localization.example "$d"
python tools/rover_lab/rate_review.py "$d/rates.json" "$d/review.json"
python tools/rover_lab/rate_reference.py "$d/rates.json" "$d/review.json" "$d/reference.json" "$d/score.json"
```

Add `--verify` to repeat any step against existing output. Use a fresh folder for any change of parameters. The default is combined approach 357 with six encoders. The optional generator flag `--fault reversed` reverses the right rear channel. `--fault side` reverses the entire right side. `--fault gap` omits one sample and the reader must exit 2 without writing a review. The stationary readings are regenerated conditional on exactly the estimated offset retained by the original five-second study. The simulation is deterministic on the tested build.

The unmodified example ends with 1.334 m of learned drift, 1.662 m of average-wheel drift and 0.0033 rad of heading error. No direction contradiction was present. In the two sign-fault variants the first warning was at 2,400 ms, 300 ms after the launch sample. In the single reversed-channel case, final drift happened to fall to 103 mm because the errors partially cancelled. A small final error alone would be a poor way to check sensor wiring.

## Replace the generated data

Provide a single UTF-8 JSON object in `rates.json`, no larger than 1 MiB. The easiest schema reference is a generated example. Use a new run identifier, measured signals and a qualified sensor mounting and clock. The origin is a recorder claim. A file digest detects disagreement between saved files but cannot certify their origin. Do not relabel a generated example as recorded.

| Field | Contract |
|---|---|
| `format`, `origin` | `synchronized-rates-1` and either `synthetic` or `recorded` |
| `axes`, `units` | `forward-left-up`, `ms-mps-radps` |
| `launch` | `run`, `source` and `calibration` are short stable identifiers. `layout` is `none`, `rear`, `four` or `six`. `epoch` is a positive locally mapped clock epoch. `first_ms` is the capture time of the first stationary sample. |
| `blocks` | Integer from 1 through 100. Model training used 50 blocks. |
| `readings` | Ordered array of exactly 101 + 5 × blocks elements. All 20 ms opportunities count. |
| Each reading | `launch` is `rate_stream.Launch(**header["launch"]).key`. `index` starts at zero. `channels` lists the exact layout for this acquisition, in the order in `local_motion.LOCATIONS`. |
| Times | `taken` has `epoch`, `ms` and optional `error_ms` from 0 to 2. `received_ms` follows the latest possible acquisition and precedes expiry. Integer time throughout. |
| Health | `healthy` and `known_stationary` are booleans. The first 101 samples must have independent evidence of rest and zero requests. |
| Measurements | `request` is the left/right speed pair issued over the preceding interval. `rates` contains uncorrected, independently measured angular rates. `horizontal_yaw_rad_s` is the measured horizontal turn rate. Calibrate the axis transformation before using it. |

The report seals all three observers against the same recording. It gives the forward and lateral velocity, heading rate, unwrapped pose, optional error scale, completion time of each block and the first direction conflict. `checked_ms` records the replayed receipt time. Runtime on the reviewer machine is excluded. The heading origin is zero at reading 100. Do not substitute a motor target, shared rate or a duty value for a measurement.

For optional scoring, retain an independent synchronized pose record apart from the model input. The reference format is `initial-body-poses-1`. `key` identifies this launch. Supply matching `origin`, a distinct `source`, `independent: true` and one item per completed block in `readings`. Each item gives `taken_ms`, `x_m`, `y_m`, `yaw_rad` and `valid: true`. Express positions relative to the chassis origin and horizontal heading at launch. The scorer checks the full sealed review again before considering reference positions. A hole, unknown transform or invalid reference precludes a comparable score. Keep the unscored recording.

## Ownership

Drive and firmware owners establish signed channel identity, reset behavior, physical conversion units and the measured rate clock. Localization owns offset estimation, receipt checks and model validation. Integration owns any disagreement between the physical direction, recorded control, launch frame and surveyed motion until a cause is isolated. Check the original recording and independent reference together. A software direction alert alone cannot distinguish reversed sensing from backdriving, slip or an actuator fault.
