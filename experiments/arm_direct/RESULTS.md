# Camera-only release on new starts

The projected search made a small difference at the main 5 mm threshold. It added **one** hit in 192 matched starts and **two** in 192 shifted starts. Both paired intervals include zero. Its more repeatable effects were a smaller average error on the difficult placements and lower processing time for the camera-only reader. The continuous inverse network remained useful for very precise aims.

These are [registered synthetic comparisons](PROTOCOL.md) on a stationary bench. Every method received the same marker, measured grip and clearance checks within each start. The short path needed only the pre-grip cameras. The earlier learned methods could also use measured jaw history through lift. No method saw the final state to choose a command. [Commands and replay instructions](README.md)

## How many requests succeeded?

Each target column has 192 starts. A hit needs a verified transfer and an actual terminal handle center inside the indicated marker circle. A release outside the 5 mm circle can still satisfy the broader mechanical witness. Holds and failures remain in the denominator. Mean error in mm includes only verified transfers for that method.

| Method | Matched 1 / 5 / 10 mm | Mean | Shifted 1 / 5 / 10 mm | Mean |
| --- | ---: | ---: | ---: | ---: |
| Original release | 0 / 19 / 71 | 9.270 | 0 / 27 / 99 | 8.450 |
| Geometry templates | 1 / 46 / 106 | 6.584 | 5 / 74 / 138 | 5.567 |
| Latent templates | 1 / 51 / 107 | 6.279 | 5 / 76 / 140 | 5.351 |
| Fused templates | 1 / 52 / 107 | 6.242 | 5 / 76 / 141 | 5.351 |
| Continuous geometry | 16 / 104 / 108 | 3.935 | 17 / 136 / 140 | 2.871 |
| Fused correction | 80 / 104 / 108 | 2.798 | 114 / 136 / 140 | 1.699 |
| Goal-conditioned inverse | 88 / 104 / 108 | 2.713 | 111 / 136 / 140 | 1.708 |
| Goal-conditioned action scoring | 57 / 104 / 108 | 3.079 | 81 / 135 / 139 | 1.997 |
| Residual search | 72 / 104 / 108 | 2.869 | 97 / 136 / 141 | 1.808 |
| Latent search | 75 / 104 / 108 | 2.836 | 106 / 136 / 140 | 1.768 |
| Camera correction | 75 / 104 / 108 | 2.845 | 111 / 136 / 140 | 1.696 |
| Projected geometry | 16 / 105 / 110 | 3.790 | 18 / 137 / 145 | 2.654 |
| Projected camera correction | 75 / 105 / 110 | 2.705 | 112 / 138 / 145 | 1.464 |
| Projected with point veto | 75 / 105 / 105 | 0.863 | 112 / 138 / 138 | 0.685 |
| Projected with interval veto | 75 / 103 / 103 | 0.801 | 112 / 138 / 138 | 0.685 |

The common grip path declined 71 matched and 43 shifted requests. It declined **all 72 non-targets**. Every admitted target grip reached mechanical simulation. The 923 matched and 1,174 shifted trials count distinct commands within each start, with identical commands shared. They are correlated alternatives. They do not increase the sample of independent starts.

- **Matched.** Among 121 attempts per unrestricted method, the two projected methods verified 121. Every other unrestricted method verified 120. On start 87 the baseline command failed the mechanical receiving-zone check. The projection changed that release and verified it, still 13.472 mm from the requested marker.
- **Shifted.** Every unrestricted method verified 149 attempts except goal-conditioned action scoring, which verified 148. Its release lost grip on start 80. This is the `direct` method, distinct from the continuous `inverse` network. The loss occurred in the unaltered study.
- No other grip loss, unintended contact or mechanical refusal occurred in this sample. Zero observed contacts does not establish a safe rate. A separate imposed low-friction replay is excluded from all counts.

## What changed at the boundary?

Projection changed 14 matched and 13 shifted camera commands. Comparing projected correction with camera correction along the earlier interpolation line, the paired 5 mm gain was +0.52 percentage points [0.00, 1.56] matched and +1.04 [0.00, 2.60] shifted. Neither group lost a prior 5 mm hit. On the 120 and 149 jointly verified releases, mean error changed by −0.230 mm [−0.435, −0.086] and −0.232 mm [−0.391, −0.105]. In each group 13 jointly verified commands improved, with the others unchanged. Intervals use 4,000 whole-start paired resamples. Secondary comparisons are descriptive.

The boundary search addresses only the measured release model. On matched starts it used 14 projections, 102 interpolated positions and five fallbacks. Two attempts reached the anchor limit and three reached the edge budget. On shifted starts it used 13 projections, 135 interpolations and one fallback. Projected correction and projected geometry tied at 105 matched hits at 5 mm. The learned correction improved jointly verified mean error over projected geometry by 1.085 mm [0.920, 1.252] matched and 1.190 mm [1.045, 1.329] shifted.

## Does the inverse still help?

The [earlier exploratory 1 mm result](../arm_futures/CONTINUOUS.md) motivated an independent threshold comparison here. At 5 mm, inverse, latent search, continuous geometry and fused correction tied in both groups. At 1 mm, inverse versus latent had 15 wins and two losses matched, 11 wins and six losses shifted.

| Inverse minus comparator | Matched 1 mm gain in points | Shifted 1 mm gain in points | Matched mean error change, mm | Shifted mean error change, mm |
| --- | ---: | ---: | ---: | ---: |
| Continuous geometry | +37.50 [30.21, 44.79] | +48.96 [41.67, 55.74] | −1.223 [−1.403, −1.047] | −1.162 [−1.313, −1.006] |
| Fused correction | +4.17 [−0.52, 8.85] | −1.56 [−6.25, 3.13] | −0.086 [−0.148, −0.027] | +0.009 [−0.050, 0.072] |
| Latent search | +6.77 [2.60, 10.94] | +2.60 [−1.56, 6.77] | −0.124 [−0.180, −0.068] | −0.060 [−0.110, −0.006] |

These neural models use fixed synthetic fits and a proxy tool. An effect at 1 mm in this simulator cannot be read as 1 mm hardware repeatability. The flexibility of continuous commands accounted for much of the original 5 mm gain over templates.

## Does refusing low-confidence aims help?

The projected camera estimate's earlier calibrated circle covered the measured endpoint on 114/121 matched and 137/149 shifted releases. Mean radii were 1.407 and 1.258 mm. Median prediction errors were 0.671 and 0.568 mm, with 95th percentiles 1.434 and 1.386 mm. These are distances between predicted and measured positions. They differ from distances to the *requested* marker. The earlier calibration was fit on a different command distribution.

The point veto declined 16 additional matched and 11 additional shifted starts. Its remaining 105 and 138 attempts all passed at 5 mm here. That selection dropped five matched and seven shifted hits at 10 mm. Adding the interval veto declined two further genuine 5 mm hits matched and changed nothing shifted. The small conditional errors in the last table rows therefore come from selecting easier requests. A forecast is insufficient to verify physical custody.

## Processing cost

One host thread, warm runs, first 30 target starts per group, including refusals. Values are median / 95th percentile milliseconds from decoded camera arrays through grip review, prediction and checked choice. Common stages were measured once per pipeline per start. Model loading, camera collection, physical lift time, file access and simulation are excluded. These are host timings and can change with load.

| Path | Matched CPU | Matched wall | Shifted CPU | Shifted wall |
| --- | ---: | ---: | ---: | ---: |
| Earlier continuous geometry | 253.4 / 318.3 | 268.4 / 327.0 | 241.4 / 295.7 | 246.1 / 309.7 |
| Earlier inverse | 253.4 / 319.1 | 268.6 / 327.7 | 242.4 / 296.6 | 246.9 / 310.5 |
| Earlier latent | 254.1 / 324.1 | 271.0 / 333.0 | 247.2 / 303.8 | 251.1 / 317.2 |
| Camera correction | 156.8 / 262.5 | 159.9 / 278.1 | 137.2 / 195.2 | 139.7 / 203.2 |
| Projected camera correction | 160.6 / 262.5 | 164.3 / 278.0 | 137.6 / 195.3 | 140.6 / 203.2 |

Against the earlier inverse path the paired mean CPU reduction was 62.0 ms [41.1, 82.7] matched and 83.8 ms [64.6, 101.8] shifted. Much of this comes from reusing the measured footprint and skipping image preparation needed by the earlier networks. Choice alone took median 0.20 and 0.23 ms CPU for the projected reader on attempted starts, compared with 0.83 and 0.90 for inverse and 5.47 and 5.47 for latent search.

The practical starting point for a bench comparison is the camera-only reader with independent post-lift checks. Compare it with the inverse when finer precision matters and jaw feedback is available. Preserve the ability to refuse a request. Recalibrate against measured endpoints, material changes and reference drift before interpreting a margin.

## Examples to inspect

- `direct-matched-56` improves from 7.407 to 4.435 mm. The interval veto withholds it. The overlay also contains a forced low-friction stop at 3,658 ms, 20 ms after departure. The recorded reason is `unconfirmed_load`.
- `direct-matched-16` improves from 29.394 to 20.408 mm and still misses. `direct-matched-131` shows a 3.603 mm placement rejected by the interval rule.
- `direct-appearance-174` illustrates a well-founded veto. `direct-matched-87` recovers a mechanical failure while missing the smaller circle. `direct-matched-0` stays held.
- In the separate `loss` example on shifted start 80, inspect rollout 5 of the unmodified episode for the observed `lost_grip`. Ignore the separate forced overlay when interpreting that ordinary failure.
