# What helps a simulated arm aim at a marker?

[Reproduce](README.md) · [Fixed release choices](PROTOCOL.md) · [Common offset](BIAS.md) · [Continuous commands](CONTINUOUS.md) · [Interrupted transfers](INTERRUPTIONS.md)

These experiments use two synthetic RGB-D cameras and a free tool in a rigid-body simulator. The receiving region is assumed clear outside the observed workspace. No observations come from a physical rover. A verified transfer requires an observed tool pixel, mechanical completion, independent release verification and no unintended contact. The two accuracy objectives additionally require the final tool center to land within 5 or 10 mm of the requested marker.

## Fixed release choices

**Latent retrieval improved on measured geometry.** On 240 matched starts the latent policy achieved 988 of 3,120 requests within 5 mm, compared with 917 for the nearest measured option. This is **+2.28 percentage points** with a paired 95% interval of +1.70 to +2.88. It gained 79 requests and lost eight. Averaged across 13 markers per start, 56 starts improved and two regressed. On 192 starts using shifted appearances the corresponding change was +2.16 points (+1.48 to +2.84), with 62 gains and eight regressions.

**The simpler fits were competitive.** A 66-coefficient linear correction scored 986 and 1,004. Latent retrieval's advantage over that fit was +0.06 points (−0.10 to +0.22) on matched starts and 0.00 (−0.16 to +0.20) under the shift. The direct utility scorer was −0.10 points behind latent on matched starts (−0.26 to +0.03), with two gains and five regressions. Its shifted difference was −0.04 (−0.20 to +0.12). The nominal result gives no clear reason to favor one of these three learned methods for template selection alone.

Each start has one gripper approach and up to six possible releases. The setup used 384 fit starts and 96 development starts, with 1,265 and 305 simulated release commands respectively. Hold decisions were frozen by the earlier [grasp reader](../active_grasp/). Every request on a held start counts as unsuccessful. The 13 markers create different questions about the same physics. Intervals use 4,000 paired bootstrap resamples of whole starts. They describe variation within the synthetic generator.

| Evaluation | Starts | Held | Lifted | Multiple alternatives | Verified / attempted branches | Requests | Requests held | Requests verified |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| Matched | 240 | 88 | 152 | 145 | 825 / 825 | 3,120 | 1,144 | 1,976 |
| Other appearances | 192 | 39 | 153 | 148 | 854 / 854 | 2,496 | 507 | 1,989 |

Every method retained the same holds and zero mechanical refusals, unintended contacts, grip losses or other failed transfers. All 144 non-targets were withheld. The shifted conditions had a different pickup rate. Compare methods within each column. A conditional transfer rate of 100% here supplies no evidence of how well a predictor distinguishes failing commands.

| Method | Matched 5 mm | Matched 10 mm | Shifted 5 mm | Shifted 10 mm |
| --- | ---: | ---: | ---: | ---: |
| Original release, or blind to commands | 330 | 1,036 | 331 | 1,077 |
| Measured geometry | 917 | 1,759 | 950 | 1,836 |
| Linear ridge | 986 | 1,776 | 1,004 | 1,855 |
| Direct utility | 985 | 1,776 | 1,003 | 1,855 |
| Latent retrieval | **988** | 1,780 | 1,004 | 1,854 |
| Physical residual | 987 | **1,782** | **1,006** | 1,853 |
| Distilled student | 985 | 1,777 | 1,003 | 1,855 |
| Single latent member | 985 | 1,778 | 1,006 | 1,855 |
| Single without camera crops | 983 | 1,779 | 1,005 | 1,856 |
| Single without actuator history | 984 | 1,779 | 1,006 | 1,857 |
| Single without metric loss | 932 | 1,660 | 956 | 1,713 |
| Evaluation-only best available option | 1,002 | 1,783 | 1,018 | 1,859 |

The original release ignores the requested marker. Choosing the nearest measured option instead gained 18.81 points on the matched 5 mm objective (16.57 to 21.06). The latent selector finished just 14 requests short of the best outcome obtainable from this option set. Even the evaluation-only best option met just 1,002 of 3,120 matched requests. This limitation motivated a separate test of commands between the templates.

### Learning and failure checks

- **Distance preservation mattered.** At a common initialization, adding the pairwise distance constraint to the moving-average representation improved the matched 5 mm score by 1.70 points (1.19 to 2.21) and shifted score by 2.00 points (1.32 to 2.64). Across the fixed marker grid, the ratio of mean latent distance to physical distance was 0.257 without the constraint and 0.998–1.002 across the three constrained members. Effective rank increased from 1.74 to 2.07–2.10. These are measurements of an eight-coordinate embedding of a two-coordinate target.
- **Direct camera features and lift history had little separate effect.** Removing the crops during fitting cost two matched successes and one shifted success. Removing actuator history cost one and zero. Both kept the geometry derived from cameras. Withholding all history from the already fitted latent ensemble changed 205 matched choices and reduced hits from 988 to 971. The shifted counts changed from 1,004 to 989. Intervening on a deployed input and fitting without it answer different questions.
- **Alignment mattered to all policies.** Cycling the release descriptions relative to their recorded outcomes reduced matched successes from 988 to 52 for latent retrieval and 917 to 64 for geometry. The shifted counts dropped to 32 and 44. The model blind to action tied across all commands, always selecting the original. Reliance on action labels alone cannot show that a model learned better physics.
- **Risk forecasts saw no adverse labels here.** On the 825 matched alternatives, mean latent verification probability was 0.99908. Contact and loss probabilities averaged 0.00096 and 0.00098. Corresponding Brier scores were 0.00000134, 0.00000152 and 0.00000144. The five-bin calibration gaps were 0.00092, 0.00096 and 0.00098. With every observed outcome on one side, these scores reward the nearly constant answer. They cannot validate a warning system.
- **Disagreement was weak evidence of error.** Mean latent endpoint error in the lowest and highest spread quartiles was 0.788 and 0.866 mm on matched commands, and 0.824 and 0.850 mm on shifted commands. Measured carry drift was predicted with 0.378 and 0.327 mm mean absolute error. Neither estimate bounds the true transfer error.

### Predicting a release or a change between releases

Compare every verified command, then every pair of verified commands at the same lift. The rightmost quantities are root mean squared errors of the predicted *difference* in horizontal endpoints. There were 1,955 matched pairs on 145 starts and 2,056 shifted pairs on 148 starts. These pairs overlap. The latent endpoint uses the independent coordinate probe, which does not enter its selection score. The direct utility model has no predicted endpoint.

| Predictor | Matched endpoint MAE, mm | Shifted endpoint MAE, mm | Matched change RMSE, mm | Shifted change RMSE, mm |
| --- | ---: | ---: | ---: | ---: |
| Measured geometry | 1.994 | 1.917 | **0.076** | **0.071** |
| Linear ridge | 0.992 | 0.993 | 0.091 | 0.085 |
| Physical residual | 0.847 | 0.856 | 0.085 | 0.081 |
| Latent probe | **0.802** | **0.807** | 0.264 | 0.220 |
| Distilled student | 0.998 | 1.020 | 0.100 | 0.096 |
| Without metric loss | 1.856 | 1.818 | 2.669 | 2.670 |
| Blind to release | 9.162 | 9.091 | 15.054 | 15.264 |

The learned probe placed the tool center more accurately on average. Geometry already predicted the *change between commands* more accurately than any of these models. The dominant correction may therefore be common to all the options available at one lift.

### Three-dimensional path forecasts

Fit a separate linear readout after freezing the policies. Compare 19 phase-aligned positions from departure to verification. The means in the table weight each command equally. The last columns give the 95th percentile of each command's largest position error. A forecast assumes the arm will finish. Actual trajectory duration and future positions enter the evaluator only.

| Motion estimate | Matched mean, mm | Shifted mean, mm | Matched worst p95, mm | Shifted worst p95, mm |
| --- | ---: | ---: | ---: | ---: |
| Cartesian interpolation | 5.270 | 5.277 | 25.72 | 25.85 |
| Geometric and actuator readout | 1.564 | 1.485 | 5.76 | 5.54 |
| Readout including frozen latent features | **1.454** | **1.377** | **5.35** | **5.03** |

Averaging the commands at each lift before comparing starts, the latent features reduced error by another 0.109 mm relative to the simpler linear readout (95% interval 0.083 to 0.135). Under shifted appearances that reduction was 0.105 mm (0.081 to 0.129). Both readouts corrected most of the error in the Cartesian approximation. This small additional gain applies to the prescribed controller phases and cannot establish trajectory safety.

### How much did selecting the release cost?

The measurements below use one CPU thread after warm-up on a shared host. Ranking one marker among up to six options took 126 timed calls per method, rotating the order. The parameter count includes stored neural components such as the target encoder and diagnostic probe.

| Ranker | Coefficients | CPU median / p95, ms | Wall median / p95, ms |
| --- | ---: | ---: | ---: |
| Measured geometry | 0 | 0.041 / 0.178 | 0.041 / 0.191 |
| Ridge | 66 | 0.057 / 0.201 | 0.057 / 0.216 |
| Direct utility ensemble | 18,987 | 0.475 / 1.501 | 0.557 / 3.561 |
| Latent ensemble | 19,518 | 0.686 / 1.737 | 0.857 / 6.282 |
| Physical residual ensemble | 16,902 | 0.461 / 1.336 | 0.481 / 3.584 |
| Distilled student | 486 | 0.097 / 0.389 | 0.099 / 0.688 |

The shared preparation cost was much larger. On 24 records after warm-up, the original placement reader used 220.7 / 301.7 ms CPU and 339.1 / 506.5 ms wall. Preparing the candidates and crops used 275.3 / 407.8 ms CPU and 415.0 / 641.1 ms wall. The paired median increase was 68.0 ms CPU and 100.1 ms wall. Camera exposure, model loading, physical simulation and I/O are excluded. These are offline timing measurements.

### Two decisions worth replaying

- `release-matched-0`, marker 3. The measured geometry chose option 0 and missed by 8.36 mm. Latent retrieval, direct utility and ridge chose option 4 and landed 3.75 mm away. The same six release attempts support each comparison.
- `release-matched-9`, marker 6. Geometry chose option 0 and landed 4.44 mm away. The latent and direct policies chose option 1 and landed 5.64 mm away. Ridge retained option 0. This is a regression at 5 mm. Both placements met the independent transfer witness.

## One offset for the whole lift

On the 145 matched starts with multiple verified commands, measured geometry had 4.7924 mm² mean squared endpoint error when each lift received equal weight. The shared offset within each lift accounted for 4.7901 mm². Only 0.00234 mm² came from variation between commands after subtracting this offset. The corresponding errors for the latent probe were 0.8198 and 0.04579 mm². A useful predictor could learn just the part common to all releases.

An exploratory [kernel fit](BIAS.md) estimates that offset from 234 training lifts. The fused estimate reduced the shared error to **0.6007 mm²**, a difference of −4.19 mm² from geometry (paired 95% interval −4.82 to −3.58). It preserved the 0.00234 mm² command-dependent error. On 148 shifted lifts with alternatives, the shared error fell from 4.3958 to 0.5613 mm² while the command component remained 0.00198 mm².

| Inputs to the offset predictor | Matched endpoint MAE, mm | Shifted endpoint MAE, mm | Matched 5 / 10 mm | Shifted 5 / 10 mm |
| --- | ---: | ---: | ---: | ---: |
| Actuator history | 1.313 | 1.336 | 963 / 1,769 | 985 / 1,849 |
| Measured state | 0.692 | **0.648** | **993 / 1,783** | 1,011 / **1,857** |
| Both | **0.689** | 0.682 | 990 / 1,782 | **1,012** / 1,854 |

The endpoint errors average all verified options. The hit counts use all 3,120 and 2,496 requests, with the same holds, commands and zero adverse events as above. Against geometry at 5 mm, the combined fit gained 81 matched requests and lost eight (+2.34 points, +1.73 to +2.98). It gained 67 and lost five under the shift (+2.48 points, +1.80 to +3.21). Against latent retrieval the changes were +0.06 points (−0.13 to +0.26) and +0.32 (+0.12 to +0.56). The data give little reason to require the actuator input for this correction. Adding history to the measured state changed the respective scores by −0.10 (−0.29 to +0.10) and +0.04 (−0.08 to +0.16) points.

**Uncertainty.** Calibration on 56 development lifts used their 52nd ordered value for a nominal 90% circle. The fixed radius for the combined model was 1.177 mm. The variable radius averaged 1.241 mm on matched lifts and 1.161 mm under the shift. The variable circle enclosed every verified option on 141 of 152 matched lifts versus 137 for the fixed circle. Under the shift both covered 134 of 153 lifts. These are conditional localization estimates for verified commands only. Under the shift the variable circle missed some endpoints by as much as 0.983 mm beyond its stated radius.

**Time.** Across 126 warmed queries, the combined model took 0.093 / 0.461 ms CPU and 0.094 / 0.518 ms wall (median / p95). The state-only model took 0.082 / 0.354 ms CPU. These measurements include computing the correction and choosing among precomputed releases.

**Paired examples.** On matched start 229, marker 2, the combined correction switched option 0 to 4 and reduced error from 9.972 to 2.733 mm. Several other predictors agreed. On start 208, marker 5, only the combined correction switched 0 to 1. The 4.913 mm hit became a 6.113 mm miss. Start 1 retained the earlier hold with no release options.

## A small independent reader

The extracted 1,944-byte NumPy policy matched the original distilled network's choice on all 5,616 held requests, including 1,651 without a release. Maximum absolute differences were below 0.000008 in utility, 0.000004 mm in endpoint coordinates and 0.00000012 in event probability. Exact index agreement here does not guarantee agreement on a new near tie.

After skipping the first 13 multi-option requests per group, the NumPy reader took 0.042 / 0.143 ms CPU and 0.043 / 0.165 ms wall over 1,872 matched requests. The 1,911 shifted requests took 0.038 / 0.137 ms CPU and 0.038 / 0.157 ms wall. Both measurements exclude preparing the candidate set, forming observations and checking clearance. Even very fast ranking leaves those larger costs.

## A forecast cannot see a fault introduced after the decision

The [intervention](INTERRUPTIONS.md) reuses the first 48 starts of each held group, one marker per start. The selected command, predictions, observed lift and actuator history are identical for all three executions at each start. The simulator then changes either friction or the gripper opening command. The independent monitor stopped every altered transfer in these cases.

| Condition | Matched holds / verified / 5 mm | Shifted holds / verified / 5 mm | Reached commands | Recorded stop | Time from intervention |
| --- | ---: | ---: | ---: | --- | ---: |
| Original | 20 / 28 / 18 | 5 / 43 / 19 | 71 | None | — |
| Low friction | 20 / 0 / 0 | 5 / 0 / 0 | 71 | Unconfirmed load | 20 ms |
| Gripper stayed closed | 20 / 0 / 0 | 5 / 0 / 0 | 71 | Unconfirmed release | 350 ms |

There were no unintended contacts or explicit `lost_grip` events. Each imposed failure appears under its actual stop reason and counts as a failed transfer. The independent witness entered `canceling` on all 142 altered attempts. A loss of measured support triggered an early stop in the friction cases. The trace ends before the fate of the object is known. These times describe the simulated controller and monitor only.

The latent model's mean verification forecast stayed at 0.99897 on the matched lifts and 0.99904 under the appearance shift. Brier errors for verification rose from below 0.000002 on original commands to 0.99794 and 0.99808 in each forced condition. No predictor limited to the identical prefix could identify which intervention would occur. The result supports keeping independent observations through release. The virtual monitor receives load support and object-relative motion from simulated contact and pose data. A physical system would need separately measured, synchronized signals and a validated response to their absence.

## Continuous requests

**Changing the allowed positions helped more than changing the model.** With one new marker per start, the analytic inverse moved from 48 to 99 hits within 5 mm on 192 matched starts. Compared with the nearest template, that is +26.56 points (+20.31 to +32.81) with 51 gains and zero regressions. On 192 shifted starts it moved from 64 to 129 hits (+33.85 points, +27.08 to +40.63), again without regression. The latent search gained 46 and 59 hits against its own template ranking. The fused correction gained 44 and 59 against its template ranking.

Every continuous method hit the same requests at 5 mm and 10 mm. This includes the new goal-conditioned inverse network, the search with 218 latent scores and the simple geometric inverse. The inverse and latent methods chose different physical branches on 100 matched and 130 shifted starts. The measurements show where their accuracy differed below the primary tolerance.

| Group | Starts | Held | Lifted | Multiple templates | Unique branches | Independently verified |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| Matched | 192 | 75 | 117 | 109 | 752 | 752 |
| Shifted | 192 | 44 | 148 | 143 | 969 | 969 |
| Non-targets | 72 | 72 | 0 | 0 | 0 | 0 |

There were no mechanical refusals, unintended contacts, grip losses, wrong-tool proposals or other failures in this comparison. The original and new commands used the same measured lift at each start. Identical commands are counted once per start. Each target group below has 192 requests. Mean and median marker distances use verified placements only. They include every clipped, interpolated and fallback release.

| Policy | Matched 5 / 10 mm | Shifted 5 / 10 mm | Matched mean / median, mm | Shifted mean / median, mm |
| --- | ---: | ---: | ---: | ---: |
| Original | 18 / 74 | 23 / 97 | 10.009 / 9.024 | 9.036 / 8.508 |
| Nearest template | 48 / 102 | 64 / 135 | 7.440 / 5.580 | 6.351 / 5.501 |
| Template + latent | 53 / 104 | 70 / 136 | 7.198 / 5.216 | 6.117 / 5.286 |
| Template + common correction | 55 / 104 | 70 / 136 | 7.158 / 5.212 | 6.114 / 5.286 |
| Continuous analytic | 99 / 104 | 129 / 136 | 4.582 / 1.937 | 3.382 / 1.855 |
| Continuous common correction | 99 / 104 | 129 / 136 | 3.630 / 0.717 | 2.432 / 0.651 |
| Direct inverse | 99 / 104 | 129 / 136 | **3.590 / 0.693** | **2.396 / 0.612** |
| Search by direct utility | 99 / 104 | 129 / 136 | 3.921 / 1.054 | 2.621 / 0.886 |
| Search by physical residual | 99 / 104 | 129 / 136 | 3.816 / 0.928 | 2.567 / 0.863 |
| Search by latent distance | 99 / 104 | 129 / 136 | 3.775 / 0.862 | 2.528 / 0.834 |

**The long error tail persisted.** Inverse proposals were used in full on 98 of 117 matched lifts, partly on two, and fell back to a checked template on 17. Under the shift those counts were 129, one and 18 out of 148. The latent search had identical totals. Geometry used 97, three and 17 in the matched group. The fused fit used 98, three and 16. Both matched the shifted inverse totals. All 265 lifts had usable placement evidence. Radial clipping before screening affected six matched and one shifted inverse proposal, and six matched and two shifted analytic proposals. The three search methods already clipped each grid evaluation. The 95th percentile error for every continuous method was 21.37 mm matched and 14.60 mm shifted.

The common correction's circle, calibrated on the template study, covered 105 of 117 verified continuous releases and 132 of 148 under the shift. The circle radii averaged 1.238 and 1.156 mm. This measures *prediction* of the actual landing point, including landings far from the requested marker.

### Exploratory precision analysis

The tie at 5 mm motivated a closer look at smaller tolerances. These additional thresholds and paired mean error comparisons were introduced after the primary results. They are descriptive. A [separate comparison](../arm_direct/PROTOCOL.md) sets them before testing new scenes.

| Policy | Matched hits at 1 / 2 / 3 / 4 mm | Shifted hits at 1 / 2 / 3 / 4 mm |
| --- | ---: | ---: |
| Continuous analytic | 17 / 61 / 83 / 96 | 16 / 89 / 124 / 129 |
| Common correction | 78 / 95 / 97 / 99 | 104 / 129 / 129 / 129 |
| Direct inverse | 90 / 95 / 97 / 98 | 112 / 128 / 129 / 129 |
| Direct utility | 55 / 91 / 97 / 99 | 83 / 127 / 129 / 129 |
| Physical residual | 69 / 93 / 97 / 98 | 87 / 129 / 129 / 129 |
| Latent distance | 72 / 93 / 97 / 98 | 98 / 128 / 129 / 129 |

Across paired verified transfers, the direct inverse reduced mean error relative to latent search by 0.185 mm (0.142 to 0.228) matched and 0.132 mm (0.082 to 0.183) shifted. Against geometry it reduced mean error by 0.992 mm (0.825 to 1.171) and 0.986 mm (0.852 to 1.117). Against the common correction the corresponding reductions were only 0.040 mm (−0.014 to +0.095) and 0.036 mm (−0.027 to +0.096). Synthetic submillimetre differences require independent physical calibration before they can inform a rover design.

### Time from decoded observations to choice

One host thread processed the first 30 starts per group after warming up. These are sums of timed components. They include the camera reader, candidate construction and the method's required checks. Physical simulation, image capture, actuator travel, model loading and I/O are excluded. The post-lift column measures just telemetry preparation, ranking and final selection on the 17 matched and 21 shifted starts reaching a decision. The separate repeated clearance preparation for flexible policies cost another 59.5 and 60.2 ms median CPU. That cost is already included in the end-to-end columns.

| Group | Policy | CPU median / p95, ms | Wall median / p95, ms | Post-lift CPU median / p95, ms |
| --- | --- | ---: | ---: | ---: |
| Matched | Template geometry | 200.8 / 289.7 | 235.7 / 332.6 | 0.30 / 0.49 |
| Matched | Continuous analytic | 246.5 / 353.1 | 270.5 / 405.4 | 0.48 / 1.63 |
| Matched | Common correction | 246.5 / 353.1 | 269.9 / 405.4 | 0.45 / 0.97 |
| Matched | Direct inverse | 246.8 / 353.8 | 270.0 / 406.6 | 0.97 / 2.11 |
| Matched | Latent search | 250.4 / 359.3 | 273.2 / 413.3 | 5.61 / 9.89 |
| Shifted | Template geometry | 192.9 / 251.3 | 218.7 / 282.0 | 0.38 / 0.54 |
| Shifted | Continuous analytic | 247.0 / 313.6 | 270.1 / 355.3 | 0.46 / 1.21 |
| Shifted | Common correction | 247.0 / 313.6 | 270.3 / 355.3 | 0.66 / 1.07 |
| Shifted | Direct inverse | 248.0 / 314.6 | 270.9 / 356.8 | 1.06 / 2.24 |
| Shifted | Latent search | 252.6 / 321.8 | 275.2 / 364.4 | 6.83 / 9.59 |

The inverse ensemble stores 16,602 parameters. Its median complete simulated transfer took 9.002 seconds matched and 8.996 seconds shifted. The corresponding latent times were 9.004 and 8.995 seconds. The predictor latency difference is small compared with recognition and motion in this fixture.

**Replay.** On shifted start 50 the nearest template missed by 10.715 mm. The analytic inverse landed 2.312 mm from the target. The direct inverse landed 0.283 mm away and latent search 0.397 mm away. The [example command](README.md#aim-between-templates) regenerates all nine distinct executions from that start, including both stages of each search. Matched start 0 is a hold. These specific examples were selected after scoring.
