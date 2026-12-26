# Static evidence catches some shared errors

On 192 matched requests, the learned mismatch veto removed **8 of 9 false confirmations** under the shared reference, encoder and held-log shift. That is −4.17 percentage points over all starts, with a paired 95% interval from −7.29 to −1.56. The simple geometric veto made the same decisions on this condition. On 128 shifted-appearance requests both removed **2 of 4** false confirmations, −1.56 points with interval −3.91 to 0.00.

The gain depends on a visible, stationary feature. In the control that rotated any present obstacle with the marks, **all 9 and 4 false confirmations remained** under the mismatch veto. A shared error across the references can survive multiple checks. The practical preference for the next recorded-data test is the 4 mm geometric veto with explicit visibility reporting. It matched the learned model on the primary comparison and kept one additional accurate registration under a genuine lens shift. Neither method certifies placement.

The comparison was [registered](PROTOCOL.md) at `2e05a5b`. The feature extraction, numeric model, thresholds, observation definitions and scoring code were frozen at `6512faf` after a separate software pilot. The field and the two hypotheses are synthetic. A positive vote is a consistency check on a prior measurement. It has no authority to approve a motion.

## Fitting and accounting

The training pool contained 224 requests. Of those, 159 received a proposal and 139 reached the final camera window. The optimizer used the 79 fixed-camera and 80 moved-camera readings with usable point sets. In development, 64 of 96 requests received a proposal and 59 reached that window. Only **33 distinct development requests** had enough support for at least one signed comparison. The learned and geometric margins both reached the 0.02 floor. The numeric [ranker](model.json) has twelve nonnegative weights. Its largest weights are on the narrow planar kernels. Controlled camera displacement supplies the label. Physical success never enters that objective.

Every camera intervention below reuses its group's physical release, including the randomized disturbance. A confirmed placement counts as true only if the original transfer produced a measurable, settled physical endpoint within 5 mm of the goal. An accepted registration can still yield an outside or uncertain placement. An inaccurate registration differs from the actual correction by more than 1 mm at the worst point of the 250 mm survey disk. A false hold is an added withdrawal of an originally accurate registration. Losing a true confirmation is a separate cost.

| Physical record | Matched | Shifted appearance | Non-target |
| --- | ---: | ---: | ---: |
| Requests | 192 | 128 | 72 |
| Pre-motion holds | 67 | 28 | 72 |
| Wrong-tool proposals | 0 | 0 | 0 |
| Completed physical releases | 125 | 100 | 0 |
| Mechanical refusals, other stops, losses or unintended contacts | 0 | 0 | 0 |
| Added post-release contacts | 0 | 0 | 0 |
| Nonzero perturbations | 99 | 79 | 0 |
| Settled within 5 mm | 80 | 63 | 0 |

The shifted set has a different mix of requests and a different original admission rate. The contrasts below always compare the same starts within one set. Reported intervals use 4,000 paired whole-request bootstrap resamples. These are fixture-specific comparisons. The supplemental contrasts have no multiple-comparison adjustment.

## Main observations

Each cell gives **matched / shifted appearance** counts. The held-request observer includes measured gripper, optical and telemetry checks. The geometry and ranker rows add a mismatch-only veto. The strict versions require positive support. Common rotates all marks by −0.015 rad and biases both yaw records. Moved rotates both lenses by +0.015 rad. Both yield the same ideal projections for the marks.

| Reading | Reviewer | True | False | Missed | Accepted | Inaccurate | False holds | True lost | Inside disk | Outside disk |
| --- | --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| Common | Held request | 2 / 0 | 9 / 4 | 78 / 63 | 124 / 99 | 124 / 99 | 0 / 0 | 0 / 0 | 0 / 0 | 124 / 99 |
| Common | Geometry | 2 / 0 | 1 / 2 | 78 / 63 | 56 / 43 | 56 / 43 | 0 / 0 | 0 / 0 | 0 / 0 | 56 / 43 |
| Common | Ranker | 2 / 0 | 1 / 2 | 78 / 63 | 56 / 43 | 56 / 43 | 0 / 0 | 0 / 0 | 0 / 0 | 56 / 43 |
| Common | Strict geometry | 0 / 0 | 0 / 0 | 80 / 63 | 0 / 0 | 0 / 0 | 0 / 0 | 2 / 0 | 0 / 0 | 0 / 0 |
| Common | Strict ranker | 0 / 0 | 0 / 0 | 80 / 63 | 0 / 0 | 0 / 0 | 0 / 0 | 2 / 0 | 0 / 0 | 0 / 0 |
| Moved | Held request | 74 / 59 | 0 / 0 | 6 / 4 | 125 / 99 | 0 / 0 | 0 / 0 | 0 / 0 | 124 / 99 | 1 / 0 |
| Moved | Geometry | 74 / 59 | 0 / 0 | 6 / 4 | 125 / 99 | 0 / 0 | 0 / 0 | 0 / 0 | 124 / 99 | 1 / 0 |
| Moved | Ranker | 74 / 59 | 0 / 0 | 6 / 4 | 124 / 99 | 0 / 0 | 1 / 0 | 0 / 0 | 123 / 99 | 1 / 0 |
| Moved | Strict geometry | 39 / 37 | 0 / 0 | 41 / 26 | 65 / 58 | 0 / 0 | 60 / 41 | 35 / 22 | 64 / 58 | 1 / 0 |
| Moved | Strict ranker | 39 / 37 | 0 / 0 | 41 / 26 | 64 / 58 | 0 / 0 | 61 / 41 | 35 / 22 | 63 / 58 | 1 / 0 |

All accepted endpoints were measurable. The disk columns compare the settled endpoint against the optical estimate's own issued uncertainty radius. Every accepted endpoint under Common lay **outside** its stated disk, even after the mismatch veto. Some placements were confirmed correctly by coincidence. A count of true confirmations alone would conceal this problem.

* On Common the ranker reduced inaccurate registrations by 68 / 56. Relative to all requests the changes were −35.42 points [−42.19, −28.65] and −43.75 points [−52.34, −35.16]. The 56 / 43 remaining accepted registrations had sparse evidence.
* On Moved the ranker kept every true confirmation and withheld one extra accurate measurement in the matched set. The geometric veto withheld none. Requiring the ranker to endorse the correction lost 35 / 22 true confirmations. This illustrates the cost of treating missing evidence as a veto.
* The faster branch produced the same checked observation and learned decision on 1,250 / 1,000 case readings. Across the ten controls it reduced optical endpoint fits from 1,118 to 913 and 891 to 725. These repeated controls are not additional placements.

## Visibility, movement and a smaller error

| Reading | Reviewer | True | False | Inaccurate | False holds | True lost |
| --- | --- | ---: | ---: | ---: | ---: | ---: |
| Nominal | Held request | 76 / 57 | 0 / 0 | 0 / 0 | 0 / 0 | 0 / 0 |
| Nominal | Ranker | 76 / 57 | 0 / 0 | 0 / 0 | 0 / 0 | 0 / 0 |
| Nominal | Strict ranker | 76 / 57 | 0 / 0 | 0 / 0 | 0 / 0 | 0 / 0 |
| Coupled | Held request | 0 / 0 | 0 / 0 | 0 / 0 | 0 / 0 | 0 / 0 |
| Coupled | Ranker | 0 / 0 | 0 / 0 | 0 / 0 | 0 / 0 | 0 / 0 |
| Coupled | Strict ranker | 0 / 0 | 0 / 0 | 0 / 0 | 0 / 0 | 0 / 0 |
| Small common | Held request | 70 / 53 | 4 / 1 | 123 / 99 | 0 / 0 | 0 / 0 |
| Small common | Ranker | 34 / 23 | 0 / 0 | 56 / 44 | 0 / 0 | 36 / 30 |
| Small common | Strict ranker | 0 / 0 | 0 / 0 | 0 / 0 | 0 / 0 | 70 / 53 |
| No history, common | Held request | 2 / 0 | 9 / 4 | 124 / 99 | 0 / 0 | 0 / 0 |
| No history, common | Ranker | 2 / 0 | 9 / 4 | 124 / 99 | 0 / 0 | 0 / 0 |
| No history, common | Strict ranker | 0 / 0 | 0 / 0 | 0 / 0 | 0 / 0 | 2 / 0 |
| No history, moved | Held request | 74 / 59 | 0 / 0 | 0 / 0 | 0 / 0 | 0 / 0 |
| No history, moved | Ranker | 74 / 59 | 0 / 0 | 0 / 0 | 0 / 0 | 0 / 0 |
| No history, moved | Strict ranker | 0 / 0 | 0 / 0 | 0 / 0 | 125 / 99 | 74 / 59 |
| Moving, common | Held request | 2 / 0 | 9 / 4 | 124 / 100 | 0 / 0 | 0 / 0 |
| Moving, common | Ranker | 2 / 0 | 9 / 4 | 123 / 100 | 0 / 0 | 0 / 0 |
| Moving, common | Strict ranker | 0 / 0 | 8 / 3 | 64 / 59 | 0 / 0 | 2 / 0 |
| Moving, moved | Held request | 74 / 58 | 0 / 0 | 0 / 0 | 0 / 0 | 0 / 0 |
| Moving, moved | Ranker | 35 / 22 | 0 / 0 | 0 / 0 | 68 / 55 | 39 / 36 |
| Moving, moved | Strict ranker | 0 / 0 | 0 / 0 | 0 / 0 | 125 / 98 | 74 / 58 |

On Nominal all accepted corrections were below the comparison threshold. The original reviewer confirmed 76 / 57 true placements and no false ones. One matched endpoint lay outside its issued disk. Coupled leaves the commanded yaw log intact. The held-request check had already withheld the affected readings before the new comparison.

On the 0.005 rad smaller common error, the learned veto withdrew seven more inaccurate matched registrations than geometry. The paired change was −3.65 points [−6.25, −1.04]. This removed one additional false confirmation and lost two true ones. Geometry retained 36 true and one false confirmation on that matched condition. The two reviewers tied on shifted imagery. The ranker is useful for this tradeoff, with no broad advantage shown on the larger error.

| Background on Common | Starts | Entered comparison | Inaccurate before | Inaccurate after ranker | False before | False after |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| Empty | 24 / 16 | 21 / 16 | 21 / 16 | 21 / 16 | 1 / 0 | 1 / 0 |
| Obstacle | 168 / 112 | 103 / 83 | 103 / 83 | 35 / 27 | 8 / 4 | 0 / 2 |

Only the evaluator can assign those background labels. The moving-landmark interventions changed 104 / 84 post-release image sets in each direction. The empty control never changed. With the obstacle moving alongside the displaced marks, even strict checks admitted 8 / 3 false confirmations. With the obstacle following the real lens motion, the learned veto withheld 68 / 55 accurate readings and lost 39 / 36 true confirmations. The physical endpoint remained fixed throughout each comparison.

### Effect of excluding the receiving tool

The original source rectangle alone can admit pixels from a long carried tool. Applying the same ranker without receiver-connected component exclusion left 83 / 60 inaccurate accepted registrations on Common and 4 / 3 false confirmations. Exclusion reduced these to 56 / 43 and 1 / 2. Relative to the plain crop, the change in inaccurate acceptances was −14.06 points [−19.27, −9.38] and −13.28 points [−19.53, −7.81]. Filtering can also remove a nearby landmark. A disconnected fragment can remain in view. The gate never receives a simulator object mask.

## Episodes for inspection

The [example exporter](demo.py) chooses illustrations after scoring. These two starts are part of the matched denominator.

* **168** ended 11.981 mm from the goal. The changed references made it appear 4.545 mm away, inside the 5 mm limit. The two eyes supplied just nine and four retained elevated samples. The learned score was −0.526, favoring the original pose, and the false confirmation was withheld. The genuine lens change produced a 12.042 mm estimate and positive support. Moving the obstacle with the bad references raised the score to +0.225 and restored the false confirmation. The `veto` and `moving` exports use the same physical transfer.
* **98** ended 9.340 mm away and appeared only 1.908 mm away under Common. No static samples remained in either eye. The mismatch-only veto retained the false confirmation. Strict checking withheld both the bad observation and the genuine lens change.

## Incremental cost

The [timing harness](bench.py) decodes and checks each paired capture, warms each method once, then takes 12 interleaved measurements with one CPU thread. The two single-policy paths share a prebuilt rotation bank. The screened path tests static evidence before deciding whether to perform the expensive optical endpoint fit. Simulation, packet decoding, precomputation and acquisition are outside these timings.

| Example and reading | Prior single review, median / p95 ms | Screened single review, median / p95 ms |
| --- | ---: | ---: |
| 168 veto, nominal | 145.3 / 163.3 | 142.1 / 158.9 |
| 168 veto, common | 137.0 / 159.4 | 62.3 / 65.8 |
| 168 veto, moved | 128.7 / 155.6 | 152.4 / 174.5 |
| 98 unresolved, common | 173.6 / 189.4 | 208.2 / 214.8 |
| 168 moving, obstacle follows shifted marks | 142.2 / 154.4 | 169.0 / 183.2 |

Skipping a fit can save CPU when a veto fires. A retained correction incurs the extra depth processing cost. Host load varied during this run, and even repeated readings of 168 produced different times. These are selected examples on a development machine. They do not estimate rover latency.

## Recheck

The [instructions](README.md) reproduce the full comparison or a single selected measurement without loading the archive. The [manifest](SHA256SUMS) binds the report, example indexes and both fast decisions. The [separate wider-field protocol](../edge_witness/PROTOCOL.md) asks what could change with new peripheral measurements on the same starts. Its hypothetical inputs are outside all counts on this page.
