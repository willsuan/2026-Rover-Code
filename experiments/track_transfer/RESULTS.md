# The residual helped on gravel. Its confidence was optimistic.

[Repeat](README.md) · [Plan](PROTOCOL.md) · [Development comparison](SELECTION.md) · [Original Husky data](https://github.com/norlab-ulaval/MTM-Pro/tree/b709295634da3042bb555bcdfa307724943407b3/data)

The frozen recurrent correction reduced the mean two-second horizontal error **from 129.5 to 112.5 mm** across 720 windows from the held gravel site. It improved 11 of 12 recording files. The simple physical loss performed within 0.04 mm of the extra teacher objective. Keep residual prediction for further testing. The evidence for an additional benefit from the teacher is weak. The 90% disagreement-based radius covered only **69.3%** on gravel. It is unsuitable as a clearance margin.

These are recorded motion data from a Husky, trained and scored here with different inputs and splits from the data authors. The comparison holds the vehicle constant and changes ground and session. No CU model, independent motion capture, terrain contact measurements or autonomous commands enter this evaluation. A planning rollout assumes future control requests are known. It does not establish when those requests actually reached a controller.

## Frozen comparison

The primary gain was 17.07 mm (95% paired interval 10.50 to 23.30), or 13.18%. The challenger improved 495 windows and worsened 225. Giving each file equal weight increased the gain to 19.09 mm. Its gravel 95th percentile improved from 335.2 to 290.0 mm. The nominal grass mean improved by 1.25 mm (−4.55 to 5.59). The three predeclared criteria passed. The grass tail worsened from 283.2 to 307.1 mm and equal weighting by file favored the control by 0.70 mm on that site.

The method selected on development used the averaged teacher without the extra dispersion loss. All alternatives below remain diagnostics. Path is mean distance error over the 20 future observations. Yaw is absolute final heading difference. Change restricts to windows with a requested control change. Reserved restricts to windows with all 20 action pairs held out by the sign-invariant grouping rule. All other distance columns summarize final horizontal error.

### Gravel · 720 windows

| Reader | Mean mm | p95 mm | Path mm | Yaw ° | Change mm | Reserved mm |
|---|---:|---:|---:|---:|---:|---:|
| Constant observed motion | 474.4 | 1299.2 | 248.6 | 12.79 | 577.3 | 386.8 |
| Instantaneous commands | 386.1 | 1014.2 | 190.9 | 58.48 | 374.2 | 278.2 |
| Fitted linear delay | 164.9 | 345.9 | 103.3 | 7.32 | 172.0 | 129.3 |
| Saturated response | 129.5 | 335.2 | 87.6 | 4.36 | 153.9 | 92.9 |
| Half recent offset | 152.5 | 342.6 | 101.1 | 4.17 | 156.8 | 122.8 |
| Full recent offset | 203.1 | 463.0 | 129.1 | 4.88 | 177.3 | 174.6 |
| Demand history alone | 131.6 | 326.8 | 86.7 | 4.86 | 152.6 | 94.3 |
| Average response | 129.6 | 328.7 | 86.5 | 4.51 | 152.5 | 92.8 |
| Direct recurrent | 118.5 | 296.4 | 80.6 | 4.92 | 140.6 | 97.1 |
| Physical loss | 112.5 | 297.1 | 79.1 | 4.32 | 131.7 | 84.1 |
| Averaged teacher | 112.5 | 290.0 | 79.1 | 4.33 | 131.1 | 84.3 |
| Variance and covariance | 111.1 | 286.8 | 78.7 | 4.36 | 129.3 | 84.3 |
| Supply adjustment | 112.2 | 289.3 | 79.3 | 4.32 | 130.8 | 85.0 |
| Inertial and commands | 117.2 | 305.8 | 79.8 | 4.32 | 137.5 | 87.5 |

### Grass · 539 windows

| Reader | Mean mm | p95 mm | Path mm | Yaw ° | Change mm | Reserved mm |
|---|---:|---:|---:|---:|---:|---:|
| Constant observed motion | 358.5 | 1157.1 | 171.4 | 12.55 | 515.0 | 338.8 |
| Instantaneous commands | 406.0 | 876.5 | 194.1 | 65.43 | 363.2 | 416.5 |
| Fitted linear delay | 145.6 | 386.8 | 85.5 | 8.50 | 151.0 | 132.8 |
| Saturated response | 97.6 | 283.2 | 61.6 | 4.47 | 125.9 | 92.3 |
| Half recent offset | 112.0 | 320.3 | 70.5 | 4.28 | 132.2 | 101.0 |
| Full recent offset | 146.0 | 434.9 | 89.6 | 4.86 | 149.0 | 134.7 |
| Demand history alone | 99.8 | 280.1 | 62.4 | 4.84 | 124.2 | 95.8 |
| Average response | 97.5 | 283.4 | 61.2 | 4.51 | 124.1 | 92.6 |
| Direct recurrent | 101.7 | 321.8 | 63.9 | 5.26 | 127.1 | 102.9 |
| Physical loss | 95.5 | 289.5 | 59.7 | 4.47 | 121.0 | 96.8 |
| Averaged teacher | 96.3 | 307.1 | 60.5 | 4.50 | 119.8 | 97.5 |
| Variance and covariance | 95.9 | 284.3 | 60.0 | 4.42 | 118.5 | 96.4 |
| Supply adjustment | 94.7 | 280.8 | 59.7 | 4.37 | 119.9 | 95.0 |
| Inertial and commands | 97.8 | 290.0 | 61.5 | 4.29 | 119.9 | 94.5 |

## How independent are the cases?

- Grass training covered 7,732 overlapping windows from 29 eligible running files. Three other running files supplied no eligible windows. The 30-interval time check excluded three windows. The command filter removed 2,623 more. Development used 727 windows from six files after excluding 228. The five held grass files and 12 gravel files had no irregular running windows.
- An [independent reader](audit.py) checked the original named columns, the start and end of each eligible interval, the local coordinate transform using complex numbers, subgroup masks and all 27,804 development and held trajectories across the 14 readers. No recording span used in one split overlapped a span in another split. This leaves temporal dependence **within** a file. Paired intervals sample whole files 4,000 times. The 12 gravel files came from one site. Adjacent files can also be correlated.
- Of 59 distinct gravel pairs at six decimals, 41 appeared in training. On 100 gravel windows using only reserved pairs, the gain fell to 8.59 mm (2.99 to 12.33), with 66 gains and 34 losses over seven files. On 87 reserved grass windows it reversed to −5.19 mm (−24.44 to 6.70). The transfer set is substantially easier to interpret as a site change than as entirely novel commands.
- Among 231 gravel windows with a transition, the gain was 22.81 mm (14.12 to 31.80). Among 176 on grass it was 6.11 mm (−3.93 to 14.67).

## What was worth learning?

Mean gain in two-second endpoint accuracy, millimetres. Positive values favor the right-hand method. All three networks for each design used identical training orders and their own development checkpoints.

| Change | Gravel gain (95% interval) | Grass gain (95% interval) |
|---|---:|---:|
| Direct → physical residual | 5.99 (2.41, 9.22) | 6.23 (1.14, 18.27) |
| Physical residual → averaged teacher | 0.04 (−0.93, 1.20) | −0.85 (−2.60, 0.37) |
| Physical residual → variance and covariance | 1.37 (0.19, 2.83) | −0.44 (−3.56, 0.94) |
| Physical residual → supply adjustment | 0.25 (−0.97, 1.67) | 0.73 (−1.71, 2.70) |
| Physical residual → inertial with matching prior | −4.70 (−10.87, 2.17) | −2.38 (−5.73, 0.48) |

The variance penalty gave the best observed gravel mean among these six learned variants. It was a secondary comparison with no correction for multiple tests. The supply adjustment raised the projected history's effective rank from 6.96 to 10.78 out of 12 on gravel and 5.86 to 11.17 on grass relative to the plain teacher, averaging over seeds. Rank uses entropy of normalized singular values on the final observed block. A larger effective rank did not imply a corresponding improvement in physical accuracy.

## What the model missed

These interventions reuse the original trajectories as measured references. Values are mean endpoint errors of the selected teacher. A lost sensor with a known invalid bit is rejected separately. The fault tests deliberately leave the numbers plausible and unflagged.

| Input at the predictor | Gravel mm | Grass mm |
|---|---:|---:|
| Original | 112.5 | 96.3 |
| History yaw rate frozen at first sample | 122.4 | 104.0 |
| All odometry increments replaced with zero | 133.0 | 114.0 |
| Plan delayed by two ticks | 125.5 | 112.2 |
| Another window's proposed commands | 860.1 | 853.9 |
| Unsupported control mode, rejection disabled | 1544.2 | 1983.8 |

Swapping plans changed 709 of 720 and 537 of 539 command sequences respectively. Constant motion was invariant. Different commands matter to the model, but no experiment here observes what that other command would actually have done at the same start. Use [repeatable same-start physics](../action_latents/README.md) to investigate that distinction. The separately trained inertial predictor kept its original values under the odometry intervention. Use that as a separate model comparison only. No handover was tested.

The mode check withheld **818** complete gravel windows and **131** grass windows outside the supported running mode. In addition 158 gravel windows failed timing checks on those other modes. Applying the predictor anyway gives the last row of the table. Setup and return logs can contain commanded values unrelated to what moves the vehicle.

## Uncertainty and cost

A fixed 118.49 mm development radius covered 63.3% of held gravel and 72.2% of held grass windows. Scaling by seed disagreement covered 69.3% and 76.1% at mean radii 137.1 and 130.3 mm. The highest disagreement fifth had a larger mean error than the lowest fifth on both sites (144.8 vs 92.5 mm on gravel, 123.9 vs 85.9 mm on grass). Disagreement provided some ranking signal while substantially understating the required absolute margins.

Fitting both conventional responses and all 18 networks on one laptop CPU thread took 132.7 s. The independent repeat took 125.7 s. These totals sum the timed fitting and saving regions. The following measurements include observation preparation from an already validated history, prediction and integration. For the ensembles they also include seed aggregation and disagreement. Sensor acquisition, timestamp checks, external interference and a vehicle processor can change the timing substantially.

Each cell is **median / p95 milliseconds** for the first and reversed execution orders, 120 calls per order after eight warmups. Menus share the same measured history. They use other recorded requests as alternatives for compute measurements, without claiming that those were executed at the same start.

| Reader | 1 plan, A | 1 plan, B | 7 plans, A | 7 plans, B | 48 plans, A | 48 plans, B |
|---|---:|---:|---:|---:|---:|---:|
| Command filter | .121 / .272 | .108 / .243 | .148 / .326 | .140 / .301 | .364 / .763 | .354 / .780 |
| Saturated | .215 / .479 | .186 / .423 | .238 / .528 | .220 / .478 | .456 / 1.015 | .463 / .986 |
| Teacher ensemble | 1.524 / 3.183 | 1.216 / 2.687 | 1.800 / 3.845 | 1.607 / 3.161 | 3.652 / 6.891 | 3.479 / 6.647 |
| Inertial ensemble | 1.401 / 2.892 | 1.038 / 2.483 | 1.566 / 3.309 | 1.348 / 2.711 | 3.135 / 6.460 | 3.105 / 5.708 |

All numerical fits and panel results repeated exactly on this build. The two timing orders agreed on prediction bytes. Timing values will vary.

| Record | SHA-256 |
|---|---|
| Comparison | `b0919bbe9ef0669429a1eb0c4ea004bf2461a6c6aceb12a9c63ac93cb428f796` |
| Independent reconciliation | `a8ea3d34c2e78d382a7a96cafa174f72e2cbe99f5dee6232ca681498a8e62ef6` |
| First timing record | `37c319456ab0e89bce224eab5451788374b25304d188fd2e7286dd1c4e69a297` |
