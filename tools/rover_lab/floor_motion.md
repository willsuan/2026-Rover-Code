# Compare motion from floor texture with a learned camera estimate

[Recording contract](visual.md) · [Stationary check](camera_setup.md) · [Models and assumptions](../../experiments/ground_motion/README.md)

Use [floor_motion.py](floor_motion.py) on a local recording. It reports four paths against the same clock. `ground` uses only the left exposure, gyro and assumed height when alignment works. `local` uses requests and measured body rotation. `mono` learns how to combine these sources. `dual` also considers the earlier stereo estimate. Missing image evidence falls back to `local`. The recording still uses the [joined stereo schema](visual.md) so the left and stereo experiments see identical exposures.

## Replay and check

With the [experiment environment](../../experiments/ground_motion/README.md), from the repository root run

```sh
export PYTHONPATH="$PWD/experiments:$PWD/ros2_ws/src/rover_replay:$PWD/ros2_ws/src/perception"
d=run/slip-stripes
python tools/rover_lab/make_visual_fixture.py "$d" --variant bands --layout none
python tools/rover_lab/floor_motion.py "$d" "$d/floor.json"
python tools/rover_lab/floor_motion.py "$d" "$d/floor.json" --reference "$d/reference.json" --score "$d/floor-score.json"
```

Only fixture generation needs simulation. The comparison and reference reader use Python 3.11, NumPy 1.26.4 and OpenCV 4.11. To check an existing report, repeat the command that produced it with `--verify`. To cross-check the [C++ alignment implementation](../ground_alignment/README.md), add its build directory to `PYTHONPATH` and use `--native --verify`. Check numerical compatibility before assuming portability across builds.

* Run the [stationary review](camera_setup.md) separately. This reader refuses a different declared camera or transform. A real change hidden behind a matching declaration can still bias the result. Slopes, suspension displacement and nonrigid surfaces change distance scale.
* The report includes the raw payload identities, each alignment diagnostic, source availability and mixture weights, estimated body velocity, relative pose and errors against any separately supplied reference. Every estimator ignores wheel measurements. The field `turn_difference_radps` compares the body gyro result with the rate reader for the recorded layout. That diagnostic can change with encoder availability.
* A `None` pair is an explicit missing exposure and breaks the intervals on both sides. All supplied images must pass the original identity and timing checks. Reference scoring regenerates the estimates and requires the exact original report plus a distinct source and matching sample times.
* For exactly 50 intervals (five seconds), `uncertainty` gives the fixed, pooled and conditional endpoint radii from 256 synthetic calibration drives. A missing cutoff stays empty. A different duration has no calibrated radius. The coverage flags require a separate pose reference. The distances are experimental estimates under synthetic conditions. The output never authorizes a command.

## A selected failure

The same high-slip drive (357) gives these five-second endpoint errors in millimetres. This is a diagnostic example with changed rendering, one underlying trajectory, and 1,433.3 mm error for `local`. The last column gives the conditional radius for `dual`. The learned models were selected using development drives.

| Variant | Ground | Mono | Dual | Dual radius |
|---|---:|---:|---:|---:|
| Ordinary | 22.5 | 45.9 | 39.3 | 42.6 |
| Stripes | 73.2 | 624.4 | 346.9 | 94.5 |
| Weak texture | 25.1 | 723.9 | 101.0 | 56.9 |
| Blur and misregistration | 266.1 | 1,279.5 | 86.5 | 119.6 |
| Eight missing exposures | 78.6 | 60.4 | 64.1 | 222.6 |
| All missing | 1,433.3 | 1,433.3 | 1,433.3 | 518.0 |

The conditional radius misses on stripes, weak texture and complete loss. A plausible confidence estimate can conceal a large error when the motors are asked to move and the rover barely advances. Direct alignment also fails on some surfaces. Keep every fallback interval in the comparison and collect independent motion measurements before drawing conclusions about real slip.

## Rebuild the inference profile

Use the pinned development choice and the independent calibration partition. With the variables in the [training guide](../../experiments/ground_motion/README.md) run

```sh
python -m ground_motion.profile "$g" "$m" "$d" experiments/ground_motion/ground-motion-1.json --verify
```

The profile identifies the two selected checkpoints, earlier readers, source digests, sample period, assumed height and calibration limits. No held-out scores enter this export.
