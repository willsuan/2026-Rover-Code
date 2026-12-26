# The camera exposed false confirmations with no access to the disturbance

This is the [registered mixed-force comparison](PROTOCOL.md) using the original bulk depth renderer. A later gripper pilot found differences at some box edges between the bulk and per-ray intersections. Keep this result with its [renderer sensitivity check](../release_render/PROTOCOL.md). The physical transfers and contact records were scored independently of these post-release pixels.

## Every request remains in the ledger

The matched group contained 384 new starts, with 143 earlier holds and 241 attempts. One stopped on obstacle contact. The other 240 settled with demonstrated custody and open jaws. Exactly 160 finished within 5 mm. The shifted group had 192 starts, 32 earlier holds and 160 settled transfers, of which 101 were hits. Neither group had a mechanical refusal, grip loss, other failure or additional contact during the observation period. All 72 non-target requests stayed held.

The table gives **true / false confirmations**, followed by an illustrative total cost of five times the false count plus the number of missed genuine hits. A false reporting decision can occur after an otherwise successful grip. Changes in confirmation never change the physical outcome.

| Evidence | Matched | Cost | Shifted | Cost |
| --- | ---: | ---: | ---: | ---: |
| Never confirm | 0 / 0 | 160 | 0 / 0 | 101 |
| Slides alone | 160 / 80 | 400 | 101 / 59 | 295 |
| Slides and pre-grip forecast | 160 / 57 | 285 | 101 / 47 | 235 |
| Slides and forecast with margin | 156 / 55 | 279 | 101 / 47 | 235 |
| First optical view alone | 158 / 0 | 2 | 100 / 2 | 11 |
| Paired optical point and slides | 158 / 0 | 2 | 101 / 1 | 5 |
| Fixed 1.038 mm optical radius and slides | 148 / 0 | 12 | 93 / 0 | 8 |
| Scaled optical radius and slides | 151 / 0 | 9 | 97 / 0 | 4 |
| Table residuals, cost ratio 5 | 157 / 0 | 3 | 99 / 1 | 7 |
| Shaft residuals, cost ratio 5 | 157 / 0 | 3 | 99 / 1 | 7 |

**Primary result.** Against the pre-grip point forecast with slides, the scaled interval with slides reduced false confirmations by 14.84 percentage points [11.20, 18.49] across all matched requests. It also lost 2.34 points [1.04, 3.91] of true confirmations. Corresponding shifted changes were 24.48 points [18.74, 30.73] fewer false and 2.08 points [0.52, 4.17] fewer true confirmations. The 95% intervals use 4,000 paired start resamples. Zero observed false confirmations does not bound the deployment risk.

## Why the empirical cloud remains exploratory

The [130 weighted errors](residuals.json) came from 65 separate calibration starts. At the proposed 5:1 ratio, transporting errors in the estimated shaft axes recovered six matched hits relative to the scaled interval. It reduced cost by 0.0156 per request [0.0052, 0.0286]. Shifted imagery recovered two hits but produced one false confirmation, increasing cost by 0.0156 [−0.0208, 0.0781]. Using table axes gave the same aggregate counts. The empirical control also failed to improve consistently on the simpler paired optical point.

| Score threshold | Table matched | Shaft matched | Table shifted | Shaft shifted |
| --- | ---: | ---: | ---: | ---: |
| 1/2 | 159 / 0 | 158 / 0 | 101 / 1 | 101 / 1 |
| 5/6 | 157 / 0 | 157 / 0 | 99 / 1 | 99 / 1 |
| 20/21 | 157 / 0 | 154 / 0 | 99 / 0 | 99 / 0 |

Geometric Brier scores on the 240 available matched and 160 shifted estimates were 0.00833 and 0.00625 for the paired point decision, 0.00371 and 0.00599 for table residuals, and 0.00484 and 0.00658 for shaft residuals. Smaller values are better. Both paired intervals for shaft minus point included zero. This comparison gives no reliable reason to prefer rotating the errors, or to regard a cloud score as a calibrated hardware probability.

The final distance was between 4 and 6 mm on 25 matched and 14 shifted observations. Of the eleven and five hits in that band, the scaled interval confirmed two and three. The shaft rule at 5/6 confirmed eight and three and made one shifted false confirmation. These are small, evaluation-only slices. The scaled optical radius covered 232/240 and 157/160 actual center errors across all available estimates. The 95th percentile errors were 0.642 and 0.702 mm. An interval can cover the actual center while spanning the goal boundary.

## What happened under the hidden push

Only a previously verified transfer was eligible for further observation. There were 183 matched and 133 shifted nonzero impulses. Each row shows physical hits / eligible transfers. The reviewer never received the force group.

| Magnitude | Matched | Shifted |
| --- | ---: | ---: |
| Zero | 50 / 57 | 21 / 27 |
| 1–2 N | 58 / 65 | 44 / 45 |
| 2–3 N | 43 / 55 | 30 / 43 |
| 3–4 N | 9 / 63 | 6 / 45 |

A rule that ignored every pushed tool would suppress many real hits. In this synthetic distribution a post-release measurement is useful. The actual frequency and magnitude of disturbances remain unknown.

The first 24 available matched windows took a median 145.6 ms wall time for the interval and 148.7 ms for the combined reader. Their 95th percentiles were 253.8 and 233.7 ms. Median CPU times were 143.0 and 145.7 ms. Transporting both clouds on an existing pose took 0.033 ms median wall time and 0.093 ms at the 95th percentile. Host load varied. These warm times omit the 300 ms simulated static hold, 400 ms follow-up, capture and decoding.

## Inspect the boundary and the stop

Use the [example commands](README.md#rebuild-the-held-comparison). Selection happened after scoring.

* `mixture-matched-0-rejection` had a positive forecast. The camera measured 6.123 mm and the actual miss was 6.027 mm.
* `mixture-matched-52-boundary` landed 4.994 mm from the target. The camera measured 5.154 mm and the interval was ambiguous.
* `mixture-matched-232-recovered` landed at 4.925 mm. The interval was ambiguous. The shaft cloud placed 86.9% of its mass inside.
* `mixture-appearance-67-selected` measured 4.731 mm with a 0.459 mm radius. The actual 5.002 mm endpoint was only about two micrometres beyond the numerical cutoff. The shaft rule at 5/6 confirmed incorrectly. The interval withheld. No real system accuracy at this scale is implied.
* `mixture-matched-25-selected` stopped when the tool head touched an obstacle at 6,252 ms. The last regular sample was at 6,240 ms. Show the separate impact and leave the tool stopped. There is no follow-up force or optical confirmation.
