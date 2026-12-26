# Can the rover see a strike coming?

**A useful replay cue, a poor automatic stop rule.** On independent block D, the selected planner had three strikes. The 600 ms forecast first warned **1,180, 638 and 664 ms** before them. All three signals fell outside its claimed horizon. Confirmation moved two into the timely window but still warned on 19 of 211 unstruck starts. The candidate had no strikes on D. Its 12 warnings included ten on successful journeys. A detection rate for that arm cannot be estimated here.

This [passive study](WARNING_PROTOCOL.md) used the same simulated drives as the [route comparison](RESULTS.md). B informed the choice of monitor. D and the four stress panels were undrawn when the monitor was specified. A and C were already in generation and had yet to be examined for this comparison. Treat A+C+D as descriptive, and keep the two planners separate. Each signal was computed from the startup survey, current controller pose and last completed velocity observation, or a subset of these and the preselected reference. Simulator truth enters only during scoring and the retrospective drift comparison.

## How often did the first signal help?

**Twist** extrapolates body velocity and yaw rate for 600 ms every 200 ms. It tests the predicted suspension against the stereo blocks at 20 ms intervals. Timely means a lead of 200 through 600 ms on a non-tire force above 1 N. Early means a lead longer than 600 ms. Late means a positive lead under 200 ms. A signal at or after the first strike counts as a miss, as does silence. Only the first signal counts, even if the monitor signaled again later. An early warning may concern a different obstacle.

No geometry counts starts without a usable block model. Those starts still contribute to all applicable denominators. A nuisance is any alarm on a departure that never struck, including failed arrivals. The final column counts the subset that reached the target successfully. Changed uses different mechanics, test is uninterrupted, bands uses stripes and soft weakens the optics.

| Panel | Policy | Requests | Declines | Starts | No geometry | Strikes | Timely | Early | Late | Miss | Nuisance / unstruck | Nuisance / arrivals |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| D | selected | 256 | 42 | 214 | 48 | 3 | 0 | 3 | 0 | 0 | 23 / 211 | 5 / 160 |
| D | candidate | 256 | 70 | 186 | 48 | 0 | 0 | 0 | 0 | 0 | 12 / 186 | 10 / 170 |
| A | selected | 256 | 47 | 209 | 46 | 5 | 1 | 3 | 1 | 0 | 17 / 204 | 7 / 169 |
| A | candidate | 256 | 76 | 180 | 46 | 1 | 0 | 1 | 0 | 0 | 10 / 179 | 7 / 169 |
| C | selected | 256 | 56 | 200 | 40 | 4 | 2 | 2 | 0 | 0 | 22 / 196 | 9 / 157 |
| C | candidate | 256 | 77 | 179 | 40 | 2 | 0 | 0 | 0 | 2 | 10 / 177 | 7 / 165 |
| A+C+D | selected | 768 | 145 | 623 | 134 | 12 | 3 | 8 | 1 | 0 | 62 / 611 | 21 / 486 |
| A+C+D | candidate | 768 | 223 | 545 | 134 | 3 | 0 | 1 | 0 | 2 | 32 / 542 | 24 / 504 |
| B | selected | 256 | 49 | 207 | 48 | 3 | 1 | 0 | 0 | 2 | 17 / 204 | 8 / 166 |
| B | candidate | 256 | 70 | 186 | 49 | 4 | 2 | 1 | 1 | 0 | 12 / 182 | 9 / 169 |
| changed | selected | 128 | 28 | 100 | 27 | 4 | 1 | 2 | 0 | 1 | 2 / 96 | 2 / 78 |
| changed | candidate | 128 | 37 | 91 | 27 | 2 | 0 | 0 | 0 | 2 | 6 / 89 | 3 / 76 |
| test | selected | 128 | 3 | 125 | 88 | 0 | 0 | 0 | 0 | 0 | 1 / 125 | 1 / 122 |
| test | candidate | 128 | 9 | 119 | 88 | 0 | 0 | 0 | 0 | 0 | 0 / 119 | 0 / 116 |
| bands | selected | 64 | 21 | 43 | 7 | 5 | 2 | 3 | 0 | 0 | 6 / 38 | 0 / 8 |
| bands | candidate | 64 | 26 | 38 | 7 | 0 | 0 | 0 | 0 | 0 | 3 / 38 | 0 / 12 |
| soft | selected | 64 | 58 | 6 | 1 | 2 | 0 | 0 | 0 | 2 | 2 / 4 | 1 / 2 |
| soft | candidate | 64 | 50 | 14 | 2 | 1 | 0 | 0 | 0 | 1 | 0 / 13 | 0 / 7 |

In A+C+D the selected control signaled before all 12 strikes but only three leads fell in the specified window. The candidate missed C/24 despite the detected geometry, and C/138 where the inferred map omitted the block. It signaled early on A/34. Across changed mechanics and weak optics the monitor missed every candidate strike.

## Same observations, simpler controls

Confirmed requires two consecutive Twist signals. Uncorrected omits the camera-return shift. Current checks only the estimated present pose. Plan tests the next 600 ms of the timed reference. Lateral trips at 50 mm of estimated cross-track error at the same forward position. All controls use the same departures. Complete per-panel counts are in the [paired summary](evidence/paired_outcomes.json).

### Independent block D

| Policy | Monitor | Timely | Early | Late | Miss | Nuisance | Affected arrivals |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| selected | twist | 0 | 3 | 0 | 0 | 23 / 211 | 5 / 160 |
| selected | confirmed | 2 | 1 | 0 | 0 | 19 / 211 | 3 / 160 |
| selected | uncorrected | 0 | 2 | 0 | 1 | 24 / 211 | 5 / 160 |
| selected | current | 0 | 1 | 1 | 1 | 10 / 211 | 0 / 160 |
| selected | plan | 0 | 0 | 0 | 3 | 21 / 211 | 3 / 160 |
| selected | lateral | 0 | 2 | 0 | 1 | 80 / 211 | 36 / 160 |
| candidate | twist | 0 | 0 | 0 | 0 | 12 / 186 | 10 / 170 |
| candidate | confirmed | 0 | 0 | 0 | 0 | 11 / 186 | 9 / 170 |
| candidate | uncorrected | 0 | 0 | 0 | 0 | 13 / 186 | 12 / 170 |
| candidate | current | 0 | 0 | 0 | 0 | 1 / 186 | 0 / 170 |
| candidate | plan | 0 | 0 | 0 | 0 | 0 / 186 | 0 / 170 |
| candidate | lateral | 0 | 0 | 0 | 0 | 34 / 186 | 23 / 170 |

### A+C+D, including D

| Policy | Monitor | Timely | Early | Late | Miss | Nuisance | Affected arrivals |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| selected | twist | 3 | 8 | 1 | 0 | 62 / 611 | 21 / 486 |
| selected | confirmed | 4 | 5 | 2 | 1 | 49 / 611 | 15 / 486 |
| selected | uncorrected | 3 | 7 | 1 | 1 | 63 / 611 | 21 / 486 |
| selected | current | 1 | 2 | 2 | 7 | 31 / 611 | 10 / 486 |
| selected | plan | 3 | 4 | 0 | 5 | 53 / 611 | 16 / 486 |
| selected | lateral | 0 | 5 | 1 | 6 | 216 / 611 | 110 / 486 |
| candidate | twist | 0 | 1 | 0 | 2 | 32 / 542 | 24 / 504 |
| candidate | confirmed | 0 | 1 | 0 | 2 | 21 / 542 | 17 / 504 |
| candidate | uncorrected | 0 | 1 | 0 | 2 | 30 / 542 | 23 / 504 |
| candidate | current | 0 | 0 | 0 | 3 | 1 / 542 | 0 / 504 |
| candidate | plan | 0 | 0 | 0 | 3 | 0 / 542 | 0 / 504 |
| candidate | lateral | 0 | 1 | 0 | 2 | 88 / 542 | 60 / 504 |

On the candidate, Lateral produced 88 alarms on 542 unstruck departures, 60 of them on successful arrivals. Twist produced 32 and 24. Simply checking the current pose warned on one unstruck departure and missed all three strikes.

## Lead on every incident

Times are milliseconds from departure for first force, then milliseconds **before** first force for each detector. A dash means it never signaled. A negative number means it signaled after the strike. Cases shared by the two policies are paired. These counts include all development and stress incidents.

| ID | Policy | First force ms | twist | confirmed | uncorrected | current | plan | lateral | Twist timing |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| D/32 | selected | 6780 | 1180 | 980 | 1380 | 980 | — | 4780 | early |
| D/66 | selected | 4238 | 638 | 438 | — | — | — | 2038 | early |
| D/204 | selected | 3464 | 664 | 464 | 664 | 64 | — | — | early |
| A/30 | selected | 3216 | 616 | 416 | 616 | 16 | — | — | early |
| A/112 | selected | 4476 | 1076 | 876 | 1076 | 476 | 1276 | — | early |
| A/152 | selected | 5972 | 1972 | 1772 | 1972 | — | 1172 | 1972 | early |
| A/199 | selected | 4886 | 286 | 86 | 286 | — | 486 | — | timely |
| A/233 | selected | 4326 | 126 | — | 126 | — | 326 | — | late |
| A/34 | candidate | 2596 | 1196 | 996 | 1196 | — | — | — | early |
| C/47 | selected | 6242 | 2242 | 2042 | 2242 | 642 | 2242 | 642 | early |
| C/68 | selected | 5822 | 1422 | 1222 | 1222 | — | 1422 | 22 | early |
| C/163 | selected | 5444 | 244 | 44 | 244 | — | — | 2244 | timely |
| C/165 | selected | 3866 | 466 | 266 | 266 | — | 466 | — | timely |
| C/24 | candidate | 5618 | — | — | — | — | — | 2018 | miss |
| C/138 | candidate | 2770 | — | — | — | — | — | — | miss |
| B/31 | selected | 6306 | — | — | — | — | — | 3906 | miss |
| B/97 | selected | 4300 | 500 | 300 | 300 | — | — | 700 | timely |
| B/231 | selected | 5148 | — | — | 348 | — | 348 | — | miss |
| B/31 | candidate | 6230 | 30 | — | — | — | — | 2230 | late |
| B/94 | candidate | 2558 | 358 | 158 | 358 | — | — | — | timely |
| B/129 | candidate | 3802 | 402 | 202 | 402 | — | — | 202 | timely |
| B/247 | candidate | 3766 | 2366 | 2166 | 2366 | −34 | — | 966 | early |
| changed/16 | selected | 4652 | 3052 | 2852 | 3052 | 2452 | — | 1452 | early |
| changed/25 | selected | 5158 | 358 | 158 | 358 | — | — | 158 | timely |
| changed/63 | selected | 5876 | 1476 | — | 1476 | — | 2276 | 2476 | early |
| changed/110 | selected | 3906 | — | — | — | — | — | 506 | miss |
| changed/33 | candidate | 1732 | — | — | — | — | — | — | miss |
| changed/110 | candidate | 3906 | — | — | — | — | — | 506 | miss |
| bands/17 | selected | 4046 | 646 | 446 | 646 | 46 | 446 | 646 | early |
| bands/27 | selected | 5008 | 208 | 8 | 208 | — | — | — | timely |
| bands/33 | selected | 3220 | 820 | 620 | 820 | 20 | 820 | — | early |
| bands/37 | selected | 4384 | 584 | 384 | 584 | −16 | — | 184 | timely |
| bands/58 | selected | 5476 | 3876 | 3676 | 3876 | 2476 | 4076 | 2676 | early |
| soft/28 | selected | 4590 | — | — | — | — | — | 1990 | miss |
| soft/45 | selected | 2676 | — | — | — | — | — | — | miss |
| soft/45 | candidate | 2676 | — | — | — | — | — | — | miss |

## Two development cases for replay

| Drive | True lateral error 1 s before strike | At warning | Estimated at warning | At strike | Signal | Strike |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| B/97 selected | +49.17 mm | +80.29 mm | +66.45 mm | +90.43 mm | 3,800 ms | 4,300 ms |
| B/129 candidate | +17.76 mm | +66.42 mm | +46.74 mm | +77.77 mm | 3,400 ms | 3,802 ms |

Errors compare lateral position with the original path at the same forward coordinate, positive to the left. The solver pose is a **retrospective diagnostic**. The monitor saw the estimated pose only. On B/129 the estimate was below the 50 mm Lateral threshold at the first Twist warning. On B/97 Lateral fired earlier. The [physical stop replays](STOP_RESULTS.md) show why even a timely warning can fail.

The warning report reproduced byte for byte with SHA-256 `e0862085c7c188d55cd3cb6f5064ed6c4459773c533d866a6f5cb2f8f3cdf2b5`. [The compact ledger](evidence/README.md) retains all first signals and original force times.
