# What changed when the rover swept the suspension?

**Keep the selected camera-return planner as the reference.** On 1,024 fresh combined-condition simulations the candidate reached 673 targets without a strike, up from 652. The difference was +2.05 percentage points, with a paired 95% interval of −0.29 to +4.30. This misses the [preregistered criterion](PROTOCOL.md) for a switch. The candidate also declined 99 more requests. The [per-road evidence](evidence/README.md) retains them all.

The candidate recorded seven strikes against 15 for selected. That difference was −0.78 points (−1.66 to +0.10). Where both planners drove, strikes **rose from five to seven**. Ten previous strikes were on requests the candidate declined. The observed decrease cannot establish a lower contact probability in future runs.

## Primary comparison

Prior is the earlier optical controller without a position offset. Selected adds the learned camera-return correction. Candidate keeps that correction and changes preflight geometry, learned tracking prediction and search. Every success count includes the original 1,024 requests in its denominator. Endpoint distance percentiles in millimetres describe only departures. An unsettled drive can also have a strike.

| Policy | Starts | Declines | Detours | Arrivals | Arrival rate | Strikes | Unsettled | Median mm | p95 mm |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| Prior | 830 | 194 | 654 | 543 | 53.03% | 15 | 69 | 55.00 | 231.55 |
| Selected | 830 | 194 | 654 | 652 | 63.67% | 15 | 76 | 38.69 | 235.35 |
| Candidate | 731 | 293 | 548 | 673 | 65.72% | 7 | 25 | 30.33 | 80.43 |

Candidate gained 81 arrivals and lost 60 against selected. It added six new strike cases and removed 14. Declines rose by +9.67 points (+7.52 to +11.82) and unsettled endpoints fell by −4.98 points (−6.54 to −3.51). Relative to prior it gained 180 arrivals and lost 50, a difference of +12.70 points (+9.86 to +15.53). The strike contrast against prior was also six new and 14 removed. Reported intervals use the fixed 4,000 paired resamples. Secondary comparisons are descriptive.

| Departure decision | Requests | Selected arrivals | Candidate arrivals | Gains | Losses | Selected strikes | Candidate strikes |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| Both depart | 707 | 612 | 651 | 59 | 20 | 5 | 7 |
| Only candidate departs | 24 | 0 | 22 | 22 | 0 | 0 | 0 |
| Only selected departs | 123 | 40 | 0 | 0 | 40 | 10 | 0 |
| Both decline | 170 | 0 | 0 | 0 | 0 | 0 | 0 |

Of the candidate's 293 declines, 236 failed the clearance check at the common goal pose and 57 found no eligible path in the bounded sweep. The earlier rule returned 194 no-clear-option holds. These subgroups depend on both planners' choices. They explain the total change but do not represent random assignment to a particular kind of approach.

## Controls on block A

All six policies faced the same 256 roads. The candidate and the no-motion-residual control use identical geometric tests and search budgets. The tip control retains the forward prediction but replaces each nominal suspension capsule by just its lower end sphere.

| Policy | Starts | Declines | Arrivals | Strikes | Unsettled | Candidate gains / losses | Arrival difference, pp | New / removed strikes |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| Prior | 209 | 47 | 139 | 5 | 14 | 45 / 15 | +11.72 (+5.86 to +17.59) | 1 / 5 |
| Selected | 209 | 47 | 169 | 5 | 15 | 15 / 15 | 0.00 (−4.30 to +4.30) | 1 / 5 |
| Agreement contour | 193 | 63 | 166 | 3 | 11 | 12 / 9 | +1.17 (−2.34 to +4.69) | 1 / 3 |
| No motion residual | 183 | 73 | 164 | 2 | 8 | 5 / 0 | +1.95 (+0.39 to +3.91) | 0 / 1 |
| Tips | 180 | 76 | 169 | 1 | 5 | 0 / 0 | 0.00 (0.00 to 0.00) | 0 / 0 |
| Candidate | 180 | 76 | 169 | 1 | 5 | — | — | — |

The model that predicts tracking error recovered A/24, A/32, A/101, A/126 and A/162 against the static check and removed the A/30 strike. These controls cover one block. The whole-shaft calculation changed the chosen offsets on only A/212 relative to tips and changed no arrival or strike verdict. A [historical shaft contact](DEVELOPMENT.md) motivated the check, but this test gives it no independent credit for extra arrivals.

## What transferred?

Each cell lists **arrivals / strikes / declines / unsettled**. The four stress rows are separate from the primary panel.

| Block | Requests | Prior | Selected | Candidate | Candidate gains / losses vs selected |
| --- | ---: | ---: | ---: | ---: | ---: |
| A | 256 | 139 / 5 / 47 / 14 | 169 / 5 / 47 / 15 | 169 / 1 / 76 / 5 | 15 / 15 |
| B | 256 | 136 / 3 / 49 / 19 | 166 / 3 / 49 / 21 | 169 / 4 / 70 / 8 | 17 / 14 |
| C | 256 | 135 / 4 / 56 / 18 | 157 / 4 / 56 / 22 | 165 / 2 / 77 / 6 | 26 / 18 |
| D | 256 | 133 / 3 / 42 / 18 | 160 / 3 / 42 / 18 | 170 / 0 / 70 / 6 | 23 / 13 |
| Changed mechanics | 128 | 64 / 4 / 28 / 8 | 78 / 4 / 28 / 9 | 76 / 2 / 37 / 8 | 8 / 10 |
| Uninterrupted | 128 | 122 / 0 / 3 / 0 | 122 / 0 / 3 / 0 | 116 / 0 / 9 / 0 | 0 / 6 |
| Bands | 64 | 6 / 5 / 21 / 8 | 8 / 5 / 21 / 7 | 12 / 0 / 26 / 5 | 4 / 0 |
| Weak optics | 64 | 2 / 3 / 58 / 0 | 2 / 2 / 58 / 1 | 7 / 1 / 50 / 2 | 5 / 0 |

On uninterrupted drives all six lost arrivals came from new refusals. That stress contrast is −4.69 points (−8.59 to −1.56). On bands and weak optics even the improved totals were only 12 of 64 and 7 of 64. Restricting the analysis to departures would hide these failures.

## Every candidate strike

The first time and force refer to the earliest non-tire normal force over 1 N. Planned reserve is the smallest sampled margin across inferred blocks, both path estimates, the schedule, shafts and tires. A dash indicates no inferred block. The last two columns place the striking link in its parked configuration on the intended and executed paths against the true simulated obstacle. These retrospective numbers are in millimetres. A positive value on the executed path can coexist with actual articulated contact.

| Road | Selected also struck | First shaft | First ms | First N | Planned reserve | Parked on plan | Parked on drive |
| --- | --- | --- | ---: | ---: | ---: | ---: | ---: |
| A/34 | No | Middle right | 2,596 | 259 | 13.64 | −7.63 | +0.48 |
| B/31 | Yes | Front right | 6,230 | 326 | 35.97 | +58.78 | −2.53 |
| B/94 | No | Front left | 2,558 | 120 | 14.09 | +17.21 | −0.40 |
| B/129 | No | Rear right | 3,802 | 85 | 38.09 | +82.37 | −0.70 |
| B/247 | No | Rear left | 3,766 | 143 | 15.89 | +61.22 | −0.93 |
| C/24 | No | Rear right | 5,618 | 71 | 47.84 | +108.76 | −3.07 |
| C/138 | No | Front right | 2,770 | 179 | — | −4.76 | −3.44 |
| changed/33 | No | Front left | 1,732 | 731 | 38.28 | −17.61 | −0.91 |
| changed/110 | Yes | Front right | 3,906 | 276 | — | +80.33 | −2.58 |
| soft/45 | Yes | Front left | 2,676 | 80 | — | −2.19 | −2.19 |

Five of the six new combined-condition strikes replaced successful earlier arrivals. B/94 replaced an unsuccessful departure. A/34 and C/138 already had overlap on a perfect execution of the intended path with a parked shaft. At C/138 only two of the 72 map cells over the actual obstacle were marked. The other five combined strikes had positive rigid clearance on the intended path. In particular, at [B/129](B129.md) the steering drifted into a block that the original survey had marked.

The paired [display runs](README.md#reading-the-timing-views) show both directions of change. B/97 switched from a rear-right strike at 4,300 ms to a contact-free arrival within 8.9 mm. B/129 switched from a 21.0 mm arrival to a rear-right strike. B/114 turned a decline into an arrival within 21 mm. These illustrations were chosen after viewing outcomes.

## Why the forecast helped and why strikes remain

On 1,024 primary surveys the frozen network found 1,166 components against 1,171 physical blocks. The one-to-one matching paired 1,164, with seven missed blocks and two unpaired components. The following errors in millimetres cover only matched blocks. Each cell reports mean absolute error / 95th percentile inward error. An inward face or underestimated height can hide an intrusion.

| Box estimate | Near x | Lower y | Far x | Upper y | Height |
| --- | ---: | ---: | ---: | ---: | ---: |
| Raw | 28.13 / 15.42 | 28.39 / 14.86 | 59.89 / 4.82 | 27.89 / 20.18 | 6.96 / 7.15 |
| Fitted | 15.85 / 30.19 | 14.40 / 30.87 | 25.89 / 54.12 | 16.21 / 30.38 | 4.24 / 9.18 |
| Fitted with guards | 22.51 / 29.40 | 14.40 / 30.87 | 25.89 / 54.12 | 16.21 / 30.38 | 7.82 / 1.82 |

Fitting reduced every mean error. It also pulled some boundaries inside the true obstacle. At the far face the 95th percentile inward error grew from 4.82 mm to 54.12 mm. The height guard sharply reduced the size of large underestimates, but did not address those far faces.

Among 731 departures, 548 included tracking forecasts. Six of these struck. The simulated rover reached 52,507 of 52,952 positive forward stations. At each station use the first crossing in the solver trace. Average the absolute errors within a drive before averaging over drives. Do not extrapolate through any station the drive failed to reach.

| Pose estimate | Mean lateral mm | p95 lateral mm | Mean heading mrad | p95 heading mrad |
| --- | ---: | ---: | ---: | ---: |
| Nominal path | 14.41 | 36.93 | 24.50 | 55.16 |
| Fitted tracking path | 10.84 | 24.34 | 18.53 | 36.45 |

The tracking fit improved the lateral error on 363 of 548 drives and worsened it on 185. It improved heading on 417 and worsened it on 131. A mean prediction can guide a ranking while remaining unreliable as a hard limit. The [causal warning experiment](WARNING_RESULTS.md) tests a different question about observations after departure.

## Full preflight timing

On block A, alternate both methods on the same stored 192 × 120 grayscale stereo pairs. Warm up on eight roads. Use the median of three passes per road, then the median and 95th percentile across all 256 requests. Entries below are **median / p95 milliseconds**. Phase percentiles need not sum to the total.

| Method and clock | Stereo | Contour or network | Search | Total |
| --- | ---: | ---: | ---: | ---: |
| Selected elapsed | 11.78 / 15.01 | 0.23 / 0.46 | 10.28 / 15.06 | 22.85 / 28.81 |
| Selected thread CPU | 11.49 / 14.73 | 0.23 / 0.45 | 10.01 / 14.63 | 22.24 / 28.29 |
| Candidate elapsed | 11.73 / 15.29 | 4.21 / 6.63 | 19.50 / 38.42 | 35.77 / 55.96 |
| Candidate thread CPU | 11.50 / 14.94 | 4.09 / 6.42 | 19.11 / 36.59 | 35.54 / 54.50 |

The candidate added about 13 ms at the median and 27 ms at p95. The clock starts with the stored stereo pair and includes route ranking. It excludes acquisition, any radio link, simulation, recording and validation. Runs used a shared arm64 macOS 26.6.2 host with Python 3.11.15, NumPy 1.26.4, OpenCV 4.11.0 and MuJoCo 3.3.7, numerical libraries and OpenCV limited to one thread. These measurements are specific to that host and load.

## Verification

[Reproduction commands](README.md#reproduce) rebuild the residuals, generate the panel, simulate every policy independently in a second execution, and compare exact archives. The scorer rebuilt 134,434 controller decisions across all eight blocks and controls. The second physical pass and the second scoring pass matched. No repeat increased the sample size.

| Report outside Git | SHA-256 |
| --- | --- |
| Main comparison | `7ea3976a7a51f06257bdca849a0e2bb30674055e1ae515cc49b07efa08478182` |
| Geometry and tracking diagnostic | `2eb2cb983ac54b9fa0cb958715e759982119e45663fe0d095280762484ece7c1` |

The [compact outcomes](evidence/README.md) let a reader recheck the paired contrasts from the repository. The [separate route choice experiment](GATE_RESULTS.md) examined two proposals on C and D. It does not change the original decision.
