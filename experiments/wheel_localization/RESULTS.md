# Five seconds without a position fix

**Result.** The learned correction reduced mean final position error by 342.6 mm against six-wheel averaging under combined stress. The 95% paired interval is 335.1–349.8 mm on 1,024 new approaches. Adding difficult approaches to the fit improved the temporal model more than the change from a pointwise to a temporal architecture on this panel. The worst miss still exceeded a metre. Use independent evidence of translation before relying on a wheel-based position.

[Design](PROTOCOL.md) · [Implementation and reproduction](README.md) · [Control comparison](../feedback_study/PROTOCOL.md)

## Final position error with six measured rates

All entries are **mean distance in mm** after five seconds. All methods receive the same noisy horizontal yaw rate. The 2,048 ordinary drives contain a range of commands. Each of the other rows contains 1,024 matched approaches. These five rows share course IDs. Use the reference approach to isolate the effect of a stressor. The number of ordinary turns, pivots and reversals differs from the approach panel.

| New drives | Average | Median | Ridge | Instantaneous net | Temporal, ordinary fit | Temporal, mixed fit |
|---|---:|---:|---:|---:|---:|---:|
| Ordinary | 34.5 | 32.2 | 43.0 | 17.6 | 12.6 | **11.4** |
| Reference approach | 114.5 | 109.1 | 42.6 | 27.9 | 25.2 | **22.2** |
| Added lag | 117.3 | 112.3 | 38.7 | 29.8 | 26.3 | **22.7** |
| Low grip | 153.9 | 149.3 | 62.1 | 44.0 | 43.9 | **35.7** |
| Tall steps | 347.1 | 336.3 | 107.7 | 71.2 | 71.2 | **53.4** |
| Combined | 385.8 | 381.4 | 82.3 | 55.2 | 141.6 | **43.1** |

The combined improvement over the instantaneous net was 12.1 mm [10.8, 13.5]. The improvement over the ordinary-fit temporal model was 98.4 mm [94.0, 102.8]. Both temporal fits used the same architecture and development procedure, with more training draws and updates in the mixed fit. On the older combined panel averaging gave 372.4 mm and the mixed model 41.3 mm. On the older ordinary panel the pair scored 35.0 and 11.6 mm. The older panels are secondary comparisons. The intervals resample drives with a fixed fit. They leave training variance and simulator error out.

## Sensor availability

Each cell is **baseline / mixed model**, mean final error in mm. The first column uses requests through a nominal actuator lag for its baseline. Other columns average only measured channels. Rear and four-channel layouts use physical wheel locations. The four-channel test observes both fronts and both rears. A shared command wire cannot substitute for a wheel reading.

| Drives | No encoders | Rear pair | Front and rear | All six |
|---|---:|---:|---:|---:|
| Ordinary | 69.5 / 31.5 | 41.1 / 24.3 | 35.4 / 11.9 | 34.5 / 11.4 |
| Reference approach | 193.2 / 52.9 | 114.7 / 45.5 | 115.1 / 22.3 | 114.5 / 22.2 |
| Added lag | 209.8 / 61.9 | 117.4 / 45.0 | 117.9 / 22.9 | 117.3 / 22.7 |
| Low grip | 233.6 / 61.0 | 154.3 / 55.7 | 156.4 / 36.0 | 153.9 / 35.7 |
| Tall steps | 505.3 / 89.6 | 346.4 / 73.8 | 348.6 / 54.0 | 347.1 / 53.4 |
| Combined | 518.8 / 101.3 | 390.1 / 64.3 | 387.5 / 43.9 | 385.8 / 43.1 |

The mixed fit gained 0.8 mm [0.42, 1.15] with six versus four channels on the combined sample. This measures a narrow effect under the placeholder motor and contact model. Wheel failure isolation, traction diagnosis, changing loads and other subscribers may value the extra channels. No assumption is made about installed encoder availability.

## Large errors and uncertainty

Below, distance columns are mm. Path is the mean across all time steps. The heading column gives mean absolute error in milliradians. Coverage counts refer to an endpoint radius set on a separate 2,048-drive ordinary calibration set using the 95th percentile of observed error or error divided by accumulated learned scale.

| Six-channel mixed model | Median | p95 | Maximum | Path | Heading | Over 80 mm | Fixed coverage | Scaled coverage |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| Ordinary | 7.6 | 32.5 | 332.5 | 9.4 | 4.7 | 11 | 1,941 | 1,942 |
| Reference | 17.0 | 58.5 | 136.5 | 16.9 | 4.6 | 24 | 835 | 909 |
| Lag | 18.1 | 59.7 | 157.5 | 16.1 | 4.6 | 26 | 834 | 932 |
| Low grip | 26.4 | 91.2 | 926.4 | 26.0 | 4.6 | 74 | 610 | 779 |
| Tall steps | 27.5 | 183.4 | 865.8 | 28.3 | 4.6 | 133 | 591 | 854 |
| Combined | 23.7 | 81.3 | 1,333.8 | 24.9 | 4.6 | 53 | 716 | 968 |

The fixed radius is 32.2 mm. The scaled radius averaged 30.3 mm on ordinary drives and 69.0 mm on combined. Scaled coverage fell to 76.1% on low grip. **High coverage in one mixture cannot certify an individual estimate.** The 99th percentile of combined distance error was 636.5 mm, far above the 95th percentile.

In a post hoc check, 47 of the 53 combined misses over 80 mm had no sampled non-tire contact. The largest miss was drive 357. True translation ended at (0.643, −0.149) m. The temporal estimate ended at (1.816, −0.782) m and averaging at (2.155, −0.838) m. The estimated heading was within 0.004 rad and peak tilt was only 0.021 rad. Comparing wheel speeds against one another or checking yaw alone can leave a large common translation error. The contact label here is sampled every 20 ms and can miss brief strikes.

## Injected single faults

The 2,048 ordinary drives are replayed with one input change at a time. The reference trajectory and commands remain identical. Columns are mean final errors in mm except the two counts.

| Change | Average | Median | Mixed | Mixed p95 | Mixed over 80 mm | Scaled coverage |
|---|---:|---:|---:|---:|---:|---:|
| Omit stationary zero | 35.9 | 33.8 | 14.3 | 38.5 | 14 | 1,819 |
| Wheel rate scale +1.5% | 51.3 | 48.2 | 21.4 | 55.9 | 22 | 1,412 |
| Delay gyro 60 ms | 35.9 | 33.8 | 19.2 | 48.6 | 18 | 1,858 |
| Add 0.015 rad/s gyro drift | 56.2 | 55.1 | 43.2 | 94.3 | 341 | 812 |
| Reverse right rear sign | 393.1 | 80.5 | 891.1 | 2,176.0 | 1,836 | 1,998 |

The reversed-sign scaled radius averaged **1.97 m**. A very wide interval can have good coverage and be useless for driving. Check direction, scale and feedback path separately before interpreting drift. A fault that changes scene motion and the decision sequence needs its own closed-loop study.

## Engineering checks

All four fits, the extra 10,240 training/development traces, the 7,168 fresh traces, noisy tapes, fault variants and full score reproduced in separate runs. The temporal fits selected epochs 14 and 32. Pointwise selected epoch 31. The six-channel result uses the same frozen fit as the three restricted layouts. The temporally mixed reader has a 51,227-byte profile. Its NumPy recurrence matched the batch evaluation over 1,433,600 updates in a separate check. The maximum discrepancy over position axes was below 0.2 micrometres. Velocity differences were below 0.25 micrometres per second. This is numerical agreement, distinct from tracking accuracy.

A local Apple M4 measurement during other simulations timed 5,000 warmed calls per layout, excluding sensing, Python tuple construction, synchronization and file I/O. Six-channel median was 50.0 µs, p95 134.3 µs, p99 178.5 µs and maximum 269.2 µs. Across the four layouts p95 ranged from 127.2 to 141.4 µs. Test with real sustained contention on the destination processor.

* Score SHA-256 `a1ad684efc377b5c373a1320017264c87d11af4e24763d6cc65d7ca28ae42143`
* Stepwise replay `ce5cd30d60042aa0fbc02bf3b23995502a06fa764b68bfb9204ac34d6f57f4c6`
* Measured timing record `105b3bb44ddc4de81ed88d0bb8e473f1e2bd1bc5fa414e025f58a6ba544cd4bb`
