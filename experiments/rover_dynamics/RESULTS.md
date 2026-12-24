# What the six-wheel model can predict

**Decision.** Use the adaptive model as the prior for offline terrain experiments. Keep the identified filter as an independent comparator. Neither should be used to establish physical stopping distance, clear a path or take control. The contact geometry comes from the team's placeholder. All results on this page are simulation results.

On 4,096 previously unused drives, predicting with recent wheel and yaw measurements reduced two-second mean position error by 25.6% and heading error by 20.7% compared with the locally identified filter. The same model did worse than that filter when multiple conditions changed at once. A good average on the usual mix of commands does not carry over to a course of raised obstacles.

## Two seconds of planned motion

The [frozen experiment](PROTOCOL.md) trains on 32,768 drives, selects on 2,048 and reserves 2,048 for calibration. Each prediction uses two seconds of history, followed by a known plan. In the primary test the median actual displacement at two seconds was 0.542 m. The 10th and 90th percentiles were 0.067 m and 1.303 m. Small movements and pivots are included.

| Predictor | Mean endpoint, cm | p95, cm | Mean yaw, rad | p95, rad | Mean path error, cm | Runout error, cm |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| No-slip kinematics | 13.11 | 31.31 | 0.2532 | 0.8473 | 9.23 | 9.16 |
| Shared filter | 3.31 | 8.68 | 0.0279 | 0.0803 | 2.03 | 1.59 |
| Identified filter | 2.60 | 7.26 | 0.0201 | 0.0677 | 1.61 | 1.31 |
| Nonlinear, without readings | 3.18 | 8.76 | 0.0277 | 0.0799 | 1.97 | 1.58 |
| Fixed identification plus nonlinear | 2.15 | 6.70 | 0.0187 | 0.0648 | 1.36 | 1.20 |
| Learned identification only | 2.20 | 7.44 | 0.0164 | 0.0623 | 1.36 | 1.09 |
| **Adaptive with nonlinear correction** | **1.94** | **6.67** | **0.0159** | **0.0610** | **1.22** | **1.08** |

The largest adaptive endpoint miss was 29.50 cm. The mean yaw-rate error at the sampled interval ends was 0.0186 rad/s. None of the 4,096 primary test trajectories had detected non-tire contact in the forecast interval. At least one sampled wheel load fell below 1 N in 711. These simulator outputs are used for diagnosis only.

Paired differences use 4,000 resamples of the same drives. Relative to the identified filter, the mean gain in position was 6.65 mm with a 95% interval of 6.26–7.05 mm. The heading gain was 0.00416 rad [0.00384, 0.00451]. Relative to learned identification alone the gains were 2.69 mm [2.44, 2.94] and 0.00054 rad [0.00038, 0.00071]. The added nonlinear part helped less than the local identification step.

**The zero command exposes a limitation.** Over the following second at zero request, actual displacement from the two-second pose had a median of 9.28 cm, p95 of 20.32 cm and maximum of 29.46 cm. The adaptive error in that displacement had a p95 of 3.82 cm. The mean error in total position at three seconds was 2.15 cm. Every finite-memory candidate predicts zero twist after seven zero-command intervals. They all have the same mean speed and yaw-rate error in the last interval, 0.00243 m/s and 0.00131 rad/s. Under extra actuator lag the final speed error increased to 0.0557 m/s. These virtual velocity servos remain powered during the zero request.

## Where the result fails

All five series below use the same 1,024 sets of command profiles and underlying random draws. Even the reference concentrates on forward approaches with a raised fixture, unlike the ordinary test mix. Compare each change against that row. A higher delay changes actuator dynamics for the entire drive, including history. Each interval in the change column is a paired 95% bootstrap interval.

| Condition | Adaptive mean / p95, cm | Change in mean, cm | Mean yaw, rad | Identified mean, cm | Non-tire contact | Conditional coverage |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| Matched reference | 4.71 / 14.20 | — | 0.0364 | 4.89 | 0 | 903 / 1,024 |
| Longer actuator lag | 7.64 / 17.01 | +2.92 [2.60, 3.26] | 0.0487 | 9.00 | 0 | 587 / 1,024 |
| Low grip | 8.18 / 31.63 | +3.47 [2.91, 4.06] | 0.0701 | 8.31 | 0 | 820 / 1,024 |
| Taller fixtures | 20.28 / 56.07 | +15.56 [14.62, 16.56] | 0.1551 | 19.37 | 237 | 545 / 1,024 |
| All three | 29.10 / 64.20 | +24.39 [23.32, 25.53] | 0.2397 | 27.28 | 227 | 326 / 1,024 |

The low-grip stress had a 1.02 m maximum error. Non-tire contact cannot explain the combined failure on its own. The 797 combined cases without detected non-tire contact still averaged 30.22 cm of endpoint error. A camera, independent pose reference and knowledge of actuator timing are relevant to the next experiment.

The empirical joint path envelopes target 95% over all 20 sampled poses. On primary test the constant version covered 3,855 / 4,096 (94.1%) with radii of 8.52 cm and 0.0690 rad. Conditioning on the history and plan gave 3,862 / 4,096 (94.3%) with median radii of 5.36 cm and 0.0435 rad. Both measured fractions fell short of 95%. Under combined shift, even median conditional radii of 20.00 cm and 0.2010 rad covered only 31.8%. Treat both as diagnostic estimates.

## Sensor integrity

Perturbing only the historical readings on the primary test drives gave the following means. The exact perturbations are in the [protocol](PROTOCOL.md#final-panel-fixed-before-evaluation).

| Perturbation | Mean position, cm | Mean yaw, rad | Mean runout error, cm |
| --- | ---: | ---: | ---: |
| None | 1.94 | 0.0159 | 1.08 |
| Small independent noise | 1.96 | 0.0164 | 1.11 |
| One faulty left encoder | 2.02 | 0.0165 | 1.09 |
| Measurements one sample late | 3.32 | 0.0268 | 2.73 |
| Yaw-rate offset of 0.08 rad/s | 4.13 | 0.0360 | 1.46 |

The estimator takes a median across each side, which limits some single-encoder errors. A common timing or yaw error affects the whole estimate. Verify timestamps, stationary bias, wheel signs and side scaling independently before interpreting a field replay. Any model trained here must be compared with the same conventional filters using independent CU position measurements before drawing conclusions about the actual vehicle.

Recompute with the [protocol commands](PROTOCOL.md#final-panel-fixed-before-evaluation). The evaluation and its verification produced identical reports and numerical trajectory archives. This measures repeatability with the same software and inputs. It cannot measure how closely those inputs resemble the rover.
