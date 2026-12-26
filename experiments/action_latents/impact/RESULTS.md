# Predicting the first strike

[Design](PROTOCOL.md) · [Fit costs](SELECTION.md) · [Training](TRAINING.md) · [Frozen inputs](../locks/impact.json) · [Held identities](../locks/followups.json)

**Keep the simpler trajectory as a control.** The explicit before/after mixture improved over the earlier compact ensemble on the main simulation panel, but failed both primary tests against the same model with one trajectory. It also understated uncertainty when grip and response delay changed.

## Placement of the chassis after two seconds

Each method predicts all seven drives from each of 2,048 starts. The last four columns concern the single selected drive for the center goal with both strict screens. A held start remains in the denominator. NLL is negative log likelihood in the same coordinate units for all methods. Smaller values are better.

| Forecast | Mean / p95 error, mm | Strike Brier | Position NLL | First event NLL | Useful | Terminal | Strikes | Holds |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| Paired reference | 40.03 / 135.58 | .02471 | — | — | 270 | 164 | 0 | 1,510 |
| Earlier ensemble | 31.46 / 93.02 | .01999 | — | — | 361 | 246 | 0 | 1,398 |
| Single | 29.10 / 84.00 | .01663 | −4.98159 | .06141 | 385 | 259 | 0 | 1,375 |
| Split | 29.09 / 84.76 | .01627 | −4.98942 | .06070 | 381 | 254 | 0 | 1,381 |
| Strips | 30.90 / 92.28 | .01828 | −4.87791 | .06903 | 381 | 258 | 0 | 1,375 |
| Untimed | 29.15 / 85.10 | .01609 | −4.98319 | .06002 | 385 | 259 | 0 | 1,374 |

Split minus Single yielded −0.00784 in position NLL with a paired 95% interval of **−0.01623 to +0.00003**. The required upper bound was below zero. Mean endpoint error changed by −0.009 mm [−0.136, +0.117]. The change in useful choices was −0.195 percentage points [−0.439, 0.000], terminal arrivals −0.244 [−0.488, −0.049], holds +0.293 [+0.049, +0.586] and selected strikes zero in both. These intervals resample whole starts 4,000 times. The learned surface improved mean endpoint error by 1.81 mm [1.41, 2.22] versus strips alone, with identical useful counts.

There were 771 strikes across 14,336 candidate drives. On these branches the mean endpoint error was 38.10 mm for Split and 38.33 for Single. On strike-free branches it was 28.58 mm for both. Across all drives Split averaged 16.80 mm of path error, 17.05 mm of rolling-distance error, 24.74 mrad of heading error and 2.30 mrad of peak tilt error.

## When the uncertainty fails

| Split input | Starts | Endpoint, mm | All 28 positions covered | Useful | Terminal | Strikes | Holds |
|---|---:|---:|---:|---:|---:|---:|---:|
| Nominal | 2,048 | 29.09 | 89.79% | 381 | 254 | 0 | 1,381 |
| Opposing steps | 1,024 | 43.10 | 77.73% | 151 | 86 | 1 | 760 |
| Lag and grip | 1,024 | 87.20 | 4.49% | 266 | 29 | 0 | 607 |
| Wrong views | 2,048 | 117.21 | 15.87% | 274 | 182 | 32 | 1,402 |
| Biased yaw rate | 2,048 | 67.60 | 37.11% | 390 | 282 | 2 | 1,326 |

Center masking and full camera loss each held all 2,048 starts. With altered geometry both Split and Single selected a strike where the earlier ensemble selected none in aggregate. With lag and grip shifted the intended 90% simultaneous range covered only 46 starts. Splitting on impact cannot account for an unfamiliar actuator. Keep geometric vetoes independent and preserve all failures. No on-device latency or system-level timing result is available for these impact models. The [separate CPU benchmark](../efficient/RESULTS.md) measures the original networks only.

Reproduce with [the cluster runner](../cluster/impact.sh). The first-contact study uses the same original simulation starts as the navigation comparison. It supplies no independent physical validation.
