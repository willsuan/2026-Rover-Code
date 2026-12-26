# Reconstructing motion with missing wheel rates

**Simulation only. Keep measured rates when available.** A gyro and request history recovered most of the nominal endpoint accuracy lost when the wheel channels were removed. It did not restore the number of useful choices. A second, independent geometry check vetoed many more options. A real vehicle still needs timestamped sensor validation, measured dimensions, braking and a separate stop path.

These comparisons follow the [protocol](PROTOCOL.md) and [development selection](SELECTION.md). Every input covers the two seconds before a fork. Each of 2,048 starts supplies seven physical outcomes from the same restored state. All readers see current synthetic disparity, past requests and the same candidate menu. The gyro-free readers receive no wheel or gyro rates. The dedicated wheel-free baseline receives a gyro. Only the measured reference receives wheel rates. The simulator starts at rest. That initial condition matters.

## What transferred

All intervals below are paired 95% bootstrap intervals. Gains are reductions in error. A gain in one metric does not imply that a whole policy passed. The primary nominal forecast comparisons passed their stated criteria.

* The mixture reduced endpoint error by **18.10 mm** [17.10, 19.09] over the dedicated wheel-free model. Both 95th percentile and Brier loss improved. The useful-choice difference was −0.10 percentage points [−0.34, 0.15] with six more holds. The decision criterion failed.
* With both rate sources withheld, learned image registration improved on the request prior by **9.45 mm** [8.59, 10.31] and on fixed optical registration by **1.66 mm** [1.31, 2.02]. Brier losses improved by 0.00366 and 0.00067. Neither test established a useful-choice gain.
* Precise fixed gyro conditioning edged the mixture on uncorrupted histories by 0.42 mm [0.33, 0.52]. Adding 0.08 rad/s broke that assumption. The mixture recovered a mean absolute offset of 0.079995 rad/s. Against fixed conditioning it gained 419.35 mm [404.63, 433.54] and 0.02289 [0.01790, 0.02821] in Brier score. Fixed conditioning also had one out-of-range estimate and a separate selected strike.
* A constant gyro trace is different from a constant bias. Freezing the reading at its first value increased mixture error to 154 mm. Its range covered all 28 positions on only 31.25% of starts. The camera-only and command-only readers retained their original errors in this control.

| Inputs and reader | Mean / p95 endpoint mm | Mean at rest / excited mm | Brier | Useful | Arrived | Held | Struck |
|---|---:|---:|---:|---:|---:|---:|---:|
| Measured rates | 32.19 / 94.34 | 53.31 / 27.17 | .0226 | 376 | 254 | 1,380 | 0 |
| Dedicated wheel-free | 56.15 / 133.68 | 59.39 / 55.38 | .0351 | 14 | 6 | 2,012 | 0 |
| Population prior | 53.40 / 122.13 | 53.31 / 53.43 | .0300 | 12 | 6 | 2,017 | 0 |
| Optical | 45.61 / 107.80 | 53.31 / 43.78 | .0270 | 10 | 5 | 2,020 | 0 |
| Neural image readout | 43.95 / 107.15 | 53.31 / 41.73 | .0263 | 12 | 7 | 2,016 | 0 |
| Fixed gyro | 37.63 / 100.43 | 53.31 / 33.91 | .0243 | 11 | 5 | 2,019 | 0 |
| Gyro mixture | 38.05 / 100.52 | 53.31 / 34.43 | .0246 | 12 | 5 | 2,018 | 0 |

Counts are for one forward goal, with all holds retained. An arrival requires no strike, position error ≤150 mm and heading error ≤15°. A useful choice is within 50 mm of the best strike-free physical outcome under the registered cost. The categories overlap. On the four offset goals combined the mixture had 57 useful choices, 17 arrivals, 8,072 holds and no selected strikes out of 8,192. Without the two calibrated vetoes the mixture produced 1,762 useful forward choices and **133 strikes**. Keeping them let 32 plans through on 30 starts with no admitted strikes. The rigid check alone rejected another 1,296 plans that passed support, the estimated-rate strip and risk. This motivates a separate [geometry study](../envelope/PROTOCOL.md). These small counts cannot establish safety.

| Reader | Wheel / yaw error¹ | Path mm | Heading ° | Slip mm | Peak tilt ° | Radius mm | All 28 covered |
|---|---:|---:|---:|---:|---:|---:|---:|
| Measured | — | 18.13 | 1.625 | 19.97 | .166 | 134.6 | 90.04% |
| Dedicated wheel-free | — | 33.77 | 2.768 | 30.98 | .216 | 187.3 | 90.38% |
| Population | 10.36 / 9.68 | 34.24 | 2.413 | 27.75 | .171 | 171.1 | 90.19% |
| Optical | 6.65 / 4.65 | 26.79 | 2.175 | 24.88 | .169 | 156.1 | 90.04% |
| Neural | 6.05 / 4.26 | 25.58 | 2.106 | 24.45 | .169 | 150.1 | 89.75% |
| Fixed | 2.89 / 0 | 21.41 | 1.653 | 22.38 | .167 | 143.0 | 89.94% |
| Mixture | 2.96 / .26 | 21.60 | 1.714 | 22.43 | .167 | 143.8 | 89.89% |

¹ Historical tangential speed in mm/s and yaw in mrad/s against the simulator readings. The fixed method passes the input gyro through. A separate 3,072-start set determined simultaneous radii, strip cutoffs and strike cutoffs. At rest the available zero readings cannot distinguish motor responses. See the [calibration memory study](../identification/PROTOCOL.md).

## Faults before feature extraction

Mean endpoint errors in mm. The two shifts have 1,024 matched starts each. All others reuse the nominal test labels. Coverage and holds are for the mixture. Masking the central half or dropping the entire view makes the support check refuse every start. Errors from such starts remain diagnostic.

| Intervention | Measured | Wheel-free | Prior | Optical | Neural | Fixed | Mixture | Covered | Held |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| Opposing steps | 45.50 | 81.25 | 61.06 | 54.55 | 53.15 | 48.14 | 48.52 | 77.34% | 1,013 |
| Lag and low grip | 88.32 | 128.86 | 172.57 | 127.35 | 133.00 | 92.63 | 77.29 | 69.53% | 1,007 |
| Gyro +0.08 rad/s | 69.90 | 62.82 | 53.40 | 45.61 | 43.95 | 457.40 | 38.05 | 89.89% | 2,018 |
| Noise .003 rad/s | 32.37 | 56.13 | 53.40 | 45.61 | 43.95 | 43.22 | 40.35 | 89.11% | 2,020 |
| Noise .010 rad/s | 33.89 | 56.17 | 53.40 | 45.61 | 43.95 | 69.21 | 43.77 | 88.43% | 2,016 |
| Frozen yaw | 115.57 | 64.81 | 53.40 | 45.61 | 43.95 | 474.16 | 154.35 | 31.25% | 2,013 |
| Different exposure | 115.85 | 122.67 | 125.91 | 147.41 | 135.32 | 118.35 | 118.49 | 41.60% | 2,016 |
| Masked center | 74.89 | 85.26 | 91.30 | 91.30 | 91.30 | 78.05 | 78.38 | 62.45% | 2,048 |
| Blank | 92.22 | 101.05 | 107.06 | 107.06 | 107.06 | 95.22 | 95.52 | 59.52% | 2,048 |
| Frozen video | 32.19 | 56.16 | 53.40 | 110.79 | 79.71 | 37.63 | 38.05 | 89.94% | 2,018 |

The mixture admitted no strikes on these panels but refused almost everything. The measured model selected 31 strikes with a different exposure, nine with frozen yaw and one with bias. The neural registration check flagged all 2,048 missing views in each missing-view panel and **none** of the substituted or repeated exposures. A passing registration score cannot authenticate a camera. The lag and low-grip result is also a warning. The mixture beat measured rates on endpoint error there while its range undercovered by over 20 points and it held on 98% of starts. Keep those outcomes separate.

## Reproduction and cost

Use [the cluster wrapper](../cluster/rates.sh), [training environment](../TRAINING.md) and [locked run](../locks/rates.json). Run `run_rate_fit`, then `run_rate_panel` for `dev` using the original model archive and response archive. Supply the video and rate selections for `calibration`, followed by its archive and cutoff digest for every held panel. The [reader](replay.py) enforces each exact sensor set. The [study](study.py) separately persists inputs to scoring, masks, actions and per-start metrics. Repeat each deterministic command with `--verify`. Time measurements are separate.

One Alpine CPU worker spent 33.3 s preparing the response model and 22.3 s total fitting the three 32-epoch image readers. Median / p95 times per seven-drive read on the nominal pass were 3.24 / 3.39 ms for the dedicated wheel-free model, 6.08 / 6.30 ms measured, 9.69 / 10.09 ms mixture and 14.69 / 15.19 ms neural. The reconstructed readers include the second projection. Times exclude capture, file reads, offline evaluation and robot transport. No onboard rate is established.

The calibration SHA-256 is `213cdd3998bb2b713ad607f9f04632acc8a7dc28d899650462c663300e17ccc4`. The two passes matched on all eleven final panels. [The record](../locks/rate_results.json) lists their result digests.
