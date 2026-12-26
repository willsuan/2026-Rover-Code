# Freeze both negative selections

[Original tilt and clock losses](DRIFT.md) · [Decision protocol](PROTOCOL.md)

The second development comparison gives no reason to replace Steady. The lowest-loss added alternative, Responsive, won on only one section, 08. Its mean loss was 7% higher than Steady. Camera-fixed and world-fixed angular drift models both increased the average error.

| Gravity observer | 22 | 08 | 21 | Mean |
|---|---:|---:|---:|---:|
| Steady | 1.08888 | 2.02341 | 1.53120 | 1.54783 |
| Loose | 1.02985 | 2.15063 | 2.64331 | 1.94126 |
| Responsive | 1.23852 | 1.39730 | 2.33163 | 1.65582 |
| World | 3.32578 | 2.80348 | 3.57380 | 3.23435 |
| Tight | 2.61896 | 3.43707 | 3.97306 | 3.34303 |
| Camera | 1.77492 | 2.60552 | 2.93784 | 2.43943 |
| Stationary | 1.37045 | 2.52754 | 2.93784 | 2.27861 |

These alternatives have fixed parameters. All used the same 10, 25 and 50 m windows as the earlier fit. Stationary changes tilt noise from 3.2° to 0.35° only after 1.5 seconds of visual speed below 0.03 m/s and angular speed below 1° per second. The camera-frame rate is a single scalar bias in the right-axis rotation per metre. Its initial standard deviation is 0.02° per metre. The filter uses a 20° rejection and a normalized squared error cutoff of nine for downweighting. It caps an update at 0.7° and the drift estimate at 0.20° per metre. The [drift comparison](validation.py) repeated with SHA-256 `a7c550d4c77d4e46f1987a24f6df5cf47ab81e592297ff9769a91b5ea11b17d0`.

## Retrospective cases

Keep Clock as the original selection and Responsive as the drift follow-up. Both failed their development requirement. Report all criteria regardless. No result on 12 or 20 can reverse those decisions.

* Use each of four image streams from both previously studied sections with the same [Scalar](../path_fit/SELECTION.md) camera and distance multiplier. Repeat with the [frozen distant rotation](../distant/SELECTION.md) and the same multiplier as an additional diagnostic. No vision parameters change. Do not use the measured launch in any camera forecast.
* Retain all nine [previous direction scenarios](../direction_faults/PROTOCOL.md). Keep the raw observations and simulated edits separate. Add one case omitting tilt entirely with sun still present. Add a positive 1° and a negative 1° sustained camera right-axis tilt bias after the first third of the recording. Apply the interventions to the delivered observations outside each estimator. Preserve the unmodified launch.
* Test all sixteen tilt methods on recorded directions, no tilt and no directions. Require exact equality to Steady on the last two controls and check the no-directions rotation round trip independently. For all other faults keep Steady, Clock, Constant, Both, 30 s History and Responsive. Where a prior Scalar directional run exists, require exact reproduction of its events, update counts and trajectory.
* Score each sealed path using the same clocks, common launch and unmodified survey. Keep both decisions and report separately the effect of the distant camera under Steady. Use a single numerical worker for every replay. Measure incremental direction processing on both camera paths with recorded images, original and combined direction streams in two method orders. Keep timing separate from deterministic scores.
