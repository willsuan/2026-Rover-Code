# Confirming more stops with a known wheel envelope

With only the measured post, measured gravity and known dimensions, the projected support check confirmed **243 instead of 223** of the same 320 combined-condition map region attempts. It gained 20 and lost none (+6.25 percentage points, matched bootstrap 95% interval +3.75 to +9.06). The previous sighted region policy already placed the chassis near the middle of the accepted interval and gained one. The experiment changed no motion. It exposed a separate error in the ordinary-condition motion check.

[Protocol](PROTOCOL.md) · [Derivation and reproduction](README.md) · [Original comparison](../post_approach/RESULTS.md)

## Geometry audit

Compare 32,768 independent configurations of the cylinder-tire fixture. The draws include the extreme permitted horizontal payload locations, loads of 0 or 24 kg, arbitrary yaw relative to the test post and inclinations up to 0.35 rad. One in four configurations samples well outside nominal joint ranges. This tests geometry independent of mechanical reachability. Column three counts bounds that permit an axis within the entire 0.40–1.00 m band, before optical allowances. The last column counts non-overlap with the independent numerical distance interval.

| Bound | Mean width, m | In band | Contradictions |
| --- | ---: | ---: | ---: |
| Pivot balls | 0.414 | 5,959 | 0 |
| Support only | 0.291 | 9,159 | 0 |
| Simulated joint error ≤0.10 rad | 0.149 | 14,030 | 0 |
| Simulated joint error ≤0.025 rad | 0.088 | 15,982 | 0 |
| Same tolerance with hidden +0.22 rad bias | 0.112 | 15,051 | 12,595 |

The original interval contained all 32,768 reference intervals. The three new honest intervals contained the full reference interval 32,619 times and overlapped the reference in the other 149. For example, on a level side view, the exact lateral edge can give a stronger lower bound than the reference's inscribed polygon with sagitta allowance. The new camera exercise below includes an extra 50 micrometres of padding. Agreement with a numerical interval is an implementation check. The conditional geometric argument is separate.

With the understated joint bias the lower bound could exceed the reference upper endpoint by 105 mm and the upper bound could fall short by 131 mm. A lower cutoff decision alone would have passed 224 configurations that were definitely too close, and an upper cutoff decision alone would have passed 112 too far. Never use the sensor-assisted bound without independent calibration and error qualification.

## Reusing measured evidence

Counts are complete arrivals against the original mechanical, distance, rest and terminal location tests. The two rightmost columns add hypothetical sensors, with worst-case angle errors in radians. The support column uses no extra reading. This is an exploratory reanalysis of known cases.

| Condition | Policy | Original | Support | ±0.10 | ±0.025 |
| --- | --- | ---: | ---: | ---: | ---: |
| Ordinary, 256 | Fixed | 100 | 103 | 207 | 240 |
| | Map region | 181 | 200 | 245 | 252 |
| | Sighted region | 242 | 242 | 244 | 244 |
| Higher, 256 | Fixed | 75 | 78 | 162 | 191 |
| | Map region | 182 | 199 | 238 | 245 |
| | Sighted region | 241 | 241 | 241 | 241 |
| Combined, 320 | Fixed | 94 | 96 | 196 | 228 |
| | Map region | 223 | 243 | 295 | 303 |
| | Sighted region | 290 | 291 | 291 | 291 |
| Offset stress, 256 | Fixed | 36 | 55 | 88 | 119 |
| | Map region | 57 | 91 | 141 | 169 |
| | Sighted region | 172 | 172 | 172 | 172 |

No original success was lost. Across these three arms, two incorrect indications after earlier impacts persisted for all rules (higher map region 75 and combined sighted region 43). On ordinary sighted region 134 **all four alternatives exposed one more incorrect indication**. The distance was acceptable. Terminal speed in the scoring window peaked at 0.03298 m/s, over the 0.025 limit. The original rule refused the distance. The camera, IMU and wheel-rate check alone had accepted motion. An event latch for terrain contact cannot detect this error. Hold confirmation pending a stronger rest observation.

In a diagnostic continuation of that drive, keeping the same motor queues and issuing zero requests for an additional 400 ms left a peak 0.00301 m/s over the last ten endpoints. The chassis moved another 1.69 mm. This single case motivates testing a preset longer observation period and reacquiring the camera evidence. No original outcome changes.

Across 3,264 inspections, no reported arrival under any tested rule failed the actual distance limits. Even the artificial angle bias had no such errors on this narrow distribution. Its high contradiction count in the broad geometry audit illustrates why full-pipeline successes alone are inadequate as a sensor qualification test.

The audit SHA-256 is `64b2a8dab707710c50319f21fc97bb76f4de341706e77185fd3ed8ed2b59488b`. The combined inspection report is `e24ab7eabf03b940b880d74b62b752c1e693c8357238f6f7cd7ad780d1201582`.

Independent regeneration reproduced the complete geometry audit, original sensor receipts, reconstructed distances and all four condition reports exactly on this software stack.
