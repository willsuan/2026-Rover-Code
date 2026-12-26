# A response memory can help at rest and mislead in motion

**Offline simulation. Keep memory disabled in the main reader.** One carefully chosen two-second recording improved predictions after a stop. None of the six ranking methods changed a selected drive on any of the five final panels. Matching the identity of a vehicle alone did not make the effect travel to different dynamics.

## What was measured

[The design](PROTOCOL.md) compared 50,176 pairs of short requests before collecting the new recordings. One criterion maximized expected information about a 24-mode response model. The other minimized variance along the seven proposed drives. Both use a shared motor response prior from 6,144 synthetic histories. The [profiles](profiles.json) fix the first optimizing pair under each criterion, plus two simple controls. A separate simulated clone ran each on a clear patch with noisy yaw readings. The actual fork starts from the original restored state. There is no pose carryover, imperfect parking or collision risk between the two locations in this test.

The locked reader averages three compact residual fits, each trained for 24 epochs. `Empty` uses those same weights with no memory. `Original` is the earlier [wheel-free mixture](../missing_rates/RESULTS.md). All six readers retain its strike probabilities and admissible choices. Predictions may only affect the order of options already admitted. The measured-wheel reference is separate.

## Nominal results

The task-weighted design passed both forecast tests. On the **393 starts at rest**, average endpoint error fell by **13.85 mm** [11.78, 15.96] relative to empty. Of those starts 283 improved and 110 worsened. The across-start 95th percentile also fell. Over all 2,048 starts, task memory saved 3.20 mm [2.69, 3.69] over empty, 1.59 mm [1.15, 2.04] over straight pulses and 1.56 mm [1.30, 1.82] over turns. The 0.07 mm advantage over information maximization was inconclusive [−0.07, 0.22]. Intervals are paired 95% bootstrap intervals from 4,000 resamples of complete starts. No adjustment for multiple exploratory comparisons.

| Reader | Rest mm | Moving mm | All mm | p95 mm | Path mm | Heading ° | Slip mm | Tilt ° | Radius mm | Covered |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| Original | 53.31 | 34.43 | 38.05 | 100.52 | 21.60 | 1.714 | 22.43 | .167 | 143.8 | 89.89% |
| Empty | 53.24 | 34.32 | 37.95 | 102.14 | 21.63 | 1.714 | 22.11 | .163 | 143.5 | 89.94% |
| Straight | 46.44 | 33.96 | 36.35 | 99.29 | 20.77 | 1.583 | 22.07 | .163 | 140.9 | 90.04% |
| Turns | 45.97 | 34.02 | 36.31 | 95.34 | 20.08 | 1.706 | 21.52 | .162 | 138.6 | 89.40% |
| Information | 39.37 | 33.75 | 34.83 | 93.63 | 19.20 | 1.618 | 21.36 | .162 | 136.8 | 89.65% |
| Task | 39.40 | 33.65 | 34.76 | 92.86 | 19.17 | 1.605 | 21.41 | .162 | 136.5 | 89.45% |
| Measured wheels, separate | 53.31 | 27.17 | 32.19 | 94.34 | 18.13 | 1.625 | 19.97 | .166 | 134.6 | 90.04% |

Covered requires all four positions of all seven paths inside the calibrated radius. Motion means at least one nonzero prior request. The other 1,655 nominal starts fall in that group.

**The decision test failed.** Each reader with the shared masks held 2,018 times, made 12 useful forward choices, arrived five times, and selected zero striking paths. The other four goals together produced 57 useful choices, 17 arrivals and no selected strikes. There were no changes in the per-goal selections, even within ties in aggregate counts. Nominal Brier loss was .02458 with ten-bin calibration error .01187. The measured-wheel reference with its own different geometry and thresholds made 376 useful choices and held 1,380 times. The large difference motivates a separate [geometry study](../envelope/PROTOCOL.md).

## When memory goes wrong

These are endpoint errors in mm. Geometry and lag tests each use the 1,024 corresponding shifted starts with 205 starts at rest. `Substitute` rotates the pad record within each original block of 32 on the 2,048 nominal starts. It resamples full blocks. `Old` supplies the nominal pad recording to the paired shifted vehicle. It keeps the past requests and seven proposed drives unchanged and uses the original index from the nominal archive.

| Test | Original | Empty | Straight | Turns | Information | Task | Task at rest | Covered | Useful / held / arrived |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| Changed steps | 48.52 | 47.83 | 46.27 | 47.23 | 45.81 | 45.89 | 53.28 | 75.88% | 3 / 1,013 / 2 |
| Lag and grip | 77.29 | 79.96 | 78.81 | 128.55 | 122.71 | 129.96 | 155.83 | 28.52% | 5 / 1,007 / 0 |
| Substitute | 38.05 | 37.95 | 39.21 | 39.46 | 40.68 | 40.98 | 64.33 | 88.13% | 12 / 2,018 / 5 |
| Old | 77.29 | 79.96 | 80.21 | 80.62 | 80.84 | 80.43 | 169.80 | 66.41% | 5 / 1,007 / 0 |

All four comparisons had zero selected strikes. With changed steps, task memory gained 8.20 mm [5.42, 10.94] at rest. Substitution **added** 11.09 mm [8.80, 13.46] there. With shifted motor lag and grip, even the correct new response added 49.99 mm [45.78, 54.23] overall. Mean moving error rose from 57.80 to 123.48 mm. The older nominal record happened to do less harm on that shift, with an inconclusive 0.47 mm increase [−0.46, 1.39] overall. A predictor fitted to the original response distribution can misinterpret evidence from outside it. The stationary benefit alone gives no guarantee for moving starts.

## Pad audit and cost

These extrema cover all 14,336 simulated start records across six partitions and 57,344 restored pad runs, including related shifts. Each row combines separate extrema. Pose and load were sampled every 20 ms and the extra second at zero request never enters the reader. There were no logged pad strikes or starts with a sampled wheel load below 1 N. Contact, friction, actuators, mechanical clearances and units require physical validation before attempting any such test. The values are observations, never motion limits.

| Profile | Max excursion mm | Peak yaw rad | Peak tilt rad | Min wheel load N | Max torque Nm | Max speed at 2 / 3 s, mm/s | Max displacement at 3 s, mm |
|---|---:|---:|---:|---:|---:|---:|---:|
| Straight | 24.65 | .0125 | .0200 | 43.98 | 2.27 | 27.68 / 1.55 | .79 |
| Turns | 10.19 | .0308 | .0193 | 46.15 | 1.77 | 9.82 / .41 | .86 |
| Information | 24.61 | .0420 | .0200 | 44.28 | 2.25 | 20.12 / 1.01 | .66 |
| Task | 34.49 | .0346 | .0197 | 46.14 | 1.84 | 44.44 / 2.72 | .88 |

Use the [cluster steps](../cluster/calibration-pad.sh) with the [training setup](../TRAINING.md). Build and check the sampler, generate each pad record twice, fit the shared reader, then run development, calibration, test, geometry, lag and grip, substitution and old-memory panels. The [selection history](SELECTION.md) records the corrected source pairing. All corrected runs repeated exactly within a job. The old and corrected implementations gave identical decisions on their common panels. During the lag and grip comparison across CPU hosts the maximum absolute state change was below 0.000002. The run of record used a Genoa CPU. Training took 56.3 seconds of preparation and 81.8 seconds of fitting. On the nominal test, batch preparation took 16.63 seconds and prediction 0.90 seconds. Those are offline totals. [The audit record](../locks/memory_results.json) identifies every pad, cutoff and result.
