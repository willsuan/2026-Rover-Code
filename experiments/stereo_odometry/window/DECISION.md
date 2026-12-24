# Freeze the stereo candidate before comparing on sections 20 and 12

[Protocol](PROTOCOL.md) · [Disparity alternatives](MEASUREMENT.md)

Select **rolling, four increments, six iterations, disparity influence 0.1, original patches**. Use the original two-frame estimator as the reference. Report the incremental readout of the same optimization as a diagnostic. Keep all settings including the bounds and reset behavior at `7e67083`. Never replace a refused pair with an integrated guess. Freeze this choice before the new sections are decoded. Neither of the modified disparity estimators advances.

## Why this choice

On section 22 alone, the 95th percentile of 10 m absolute chord error was 120.44 mm for the earlier pair estimator and 120.93 for the one-increment adjustment at equal weight. With four increments and weights 4, 1, ¼ and 0.1 the rolling readout gave 130.22, 120.88, 118.40 and **117.44** mm. Extending the last option to six increments gave 118.12 mm. A new measurement pass with the original patches preserved the previous numbers.

The following table shows the median and 95th percentile in millimeters. The incremental readout uses the last two optimized poses. Rolling also propagates corrections to earlier poses within the window to the current output.

| Section | Original pair | Incremental | Rolling | Rolling with flow | Rolling with sloped patch |
| --- | ---: | ---: | ---: | ---: | ---: |
| 22 | 71.26 / 120.44 | 68.52 / 120.19 | 66.63 / 117.44 | 70.64 / 121.54 | 66.39 / 117.35 |
| 21 | 66.68 / 113.64 | 64.12 / 110.48 | 61.06 / 110.72 | 62.08 / 109.90 | 59.48 / 106.50 |
| 08 | 65.60 / 93.21 | 63.39 / 93.00 | 60.88 / 90.48 | 62.03 / 93.61 | 61.06 / 91.87 |

Flow worsened the median on all three development sections relative to unchanged patches. A sloped patch helped on 21 but worsened both statistics on 08 and added another image operation. The simple rolling estimator improved both measures on every development section relative to the original pair estimator. It had a slightly higher 95th percentile than the incremental readout on 21. On the complete section 22, visual 3D terminal errors for the original, incremental and rolling estimators were 5.956, 2.905 and 3.095 m. Their horizontal errors were 2.273, 1.139 and 1.270 m. Prioritize the protocol's local error comparison. Do not select the readout from a single endpoint.

All alternatives cover the same 432/432, 850/853 and 1,715/1,718 increments. The latter two sections break at time gaps. Their local numbers come only from connected segments. This is development evidence and the different windows overlap.

## Decision rule

Apply [the original requirements](PROTOCOL.md) separately to both reserved sections, including the coverage and terminal checks. Retain an inconclusive or negative result. Do not add an absolute scale correction, reweight either route or optimize a configuration on these outcomes. Publish the cost of acquisition processing and optimization separately.
