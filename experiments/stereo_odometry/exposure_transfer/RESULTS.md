# The gain was continuity under unequal exposure

**Advance the conditional correction to another offline comparison.** On two recorded pushcart sections, applying artificial unequal exposure broke 165 and 2 intervals for Raw. Adaptive retained all those intervals and left all original observations unchanged. It passed the [primary criteria](PROTOCOL.md) on each route. Shared glare and a common veil produced no net increase in successful windows. Large horizontal drift remains. Do not change the released camera reader or use this result as evidence of autonomous navigation.

The [University of Toronto Devon Island traverse](https://asrl.utias.utoronto.ca/datasets/devon-island-rover-navigation/rover-traverse.html) provides the recorded stereo images, timestamps, initial orientation and survey. The interventions are artificial. The terrain, motion and exposure order are recorded. Sections 12 and 20 had appeared in prior work. This comparison is retrospective, with method and criteria fixed after [development on section 22](DEVELOPMENT.md) and before replay on the two sections. There was no fit to either evaluated route.

![Distance accuracy for six treatments in each condition and section](overview.svg)

## The comparison

Start a window at each eligible exposure. Take the first subsequent frame at least 10 m along the survey. A success requires an unbroken camera chain and a 3D endpoint separation within 100 mm of the surveyed separation. A gap costs every crossing window. Counts overlap heavily and are descriptive. The last row of each table weights the three disturbances equally. Recorded images remain a separate control.

### Section 12 · 557.10 m

|Condition|Possible|Raw|Uniform|CLAHE|Local|Switch|Adaptive|
|---|---:|---:|---:|---:|---:|---:|---:|
|Recorded|2714|2700|2688|2692|2695|2700|2700|
|Glare|2714|2696|2636|2692|2689|2696|2696|
|Unequal exposure|2714|1209|0|2653|2700|2657|2700|
|Veil|2714|2693|2684|2696|2690|2697|2693|
|Three disturbances|8142|6598 (81.0%)|5320 (65.3%)|8041 (98.8%)|8079 (99.2%)|8050 (98.9%)|8089 (99.3%)|

### Section 20 · 290.63 m

|Condition|Possible|Raw|Uniform|CLAHE|Local|Switch|Adaptive|
|---|---:|---:|---:|---:|---:|---:|---:|
|Recorded|1220|1104|899|1069|1085|1104|1104|
|Glare|1220|1019|766|965|999|1019|1019|
|Unequal exposure|1220|942|0|997|996|1009|1010|
|Veil|1220|1079|993|1061|1075|1077|1079|
|Three disturbances|3660|3040 (83.1%)|1759 (48.1%)|3023 (82.6%)|3070 (83.9%)|3105 (84.8%)|3108 (84.9%)|

All six methods ran through every exposure. The original Raw streams reproduced the previously stored reduced-reader observations, including feature digests. On those same original images, Adaptive made no changes to the 2,766 and 1,443 received pairs. It reproduced all Raw observations exactly. The two original 10 m median and p95 errors were 40.72 and 76.85 mm on section 12, 67.06 and 111.63 mm on section 20. The 25 m p95 errors stayed at 139.47 and 212.32 mm. The 08 and 21 loss checks preserved all six known clock gaps, with no other rejected intervals in 2,571 opportunities.

**The simpler controls matter.** On 12, always using Local tied Adaptive on unequal exposure. It gave up five successes on the recorded frames. On 20, switching to ordinary CLAHE under the same trigger was only three successes behind Adaptive across 3,660 disturbed windows. Uniform, the earlier simulated transform, supported no 10 m window under unequal exposure on either section. The strongest claim here is recovery of continuity compared with Raw.

## What was recovered

A post-hoc count separates uninterrupted windows that both readers could measure from those restored by Adaptive. Only the unequal-exposure stream gained coverage. The [reproduction commands](README.md#reproduce-locally) print this split.

|Section|Shared windows|Raw good on shared|Adaptive good on shared|Gained on shared|Lost on shared|Restored|Good among restored|
|---|---:|---:|---:|---:|---:|---:|---:|
|12|1,216|1,209|1,210|1|0|1,498|1,490|
|20|1,128|942|932|37|47|92|78|

On 12, restored coverage accounted for 1,490 of 1,491 extra successes. On 20, the 78 restored successes outweighed a **net loss of 10** on shared windows. The p95 on those 1,128 matched windows rose from 119.97 to 123.17 mm. Over all 1,220 windows now supported it was 123.21 mm. The worst common error fell from 174.08 to 162.37 mm. On 12 the common p95 improved from 79.97 to 78.90 mm and the worst common error increased from 173.62 to 176.66 mm.

Glare changed no pass or fail status at the 100 mm threshold. On section 12 Adaptive applied a detail boost to only three pairs. On 20 it applied none. Under the veil, one success was gained and one lost on 12. Fourteen were gained and fourteen lost on 20. See [all distances and paired tails](windows.csv).

### When treatment changes

The [treatment check](SENSITIVITY.md#additional-camera-only-check) uses the same intervals for every reader. Below, each arrow goes from Raw to Adaptive under unequal exposure. Changed means the adaptive treatment changed between consecutive frames. Corrected means both received the same correction. Rejected intervals contribute zero available inliers.

|Section|Condition|Treatment|Intervals|Losses|Attempts|Support p10|Support median|
|---|---:|---:|---:|---:|---:|---:|---:|
|12|Unequal exposure|unchanged|684|0 → 0|0 → 0|97.0 → 97.0|143.0 → 143.0|
|12|Unequal exposure|changed|179|0 → 0|0 → 0|88.6 → 77.8|140.0 → 126.0|
|12|Unequal exposure|corrected|1902|165 → 0|789 → 21|12.0 → 49.0|69.0 → 101.5|
|20|Unequal exposure|unchanged|366|0 → 0|0 → 0|143.0 → 143.0|201.5 → 201.5|
|20|Unequal exposure|changed|93|0 → 0|0 → 0|137.2 → 123.2|197.0 → 178.0|
|20|Unequal exposure|corrected|983|2 → 0|155 → 0|41.0 → 87.2|114.0 → 154.0|

Switching itself coincided with lower support, but cost no interval. All recovered intervals came from periods of sustained correction. On 12, fewer weak matches required full-resolution retries, which fell from 789 to 21. On 20 retries fell from 155 to zero. Conditions differ between groups, so this is a descriptive association. See [all groups](treatments.csv).

## Local distance and route accuracy

Arrows again show Raw to Adaptive. Horizontal endpoint error uses just the original measured launch orientation. A partial Raw chain ends after 2.11 m of survey travel on 12 and 9.52 m on 20 under unequal exposure. Those two partial errors cannot be compared to complete endpoints. No orientation was supplied after a break.

|Section|Condition|Accepted intervals|Longest chain|10 m p95 on supported, mm|Horizontal endpoint, m|
|---|---|---:|---:|---:|---:|
|12|Recorded|2765 → 2765|2765 → 2765|76.85 → 76.85|43.94 → 43.94|
|12|Glare|2765 → 2765|2765 → 2765|79.88 → 79.88|54.99 → 54.88|
|12|Unequal exposure|2600 → 2765|245 → 2765|79.97 → 77.54|0.01 partial → 53.97|
|12|Veil|2765 → 2765|2765 → 2765|77.54 → 75.91|62.04 → 58.06|
|20|Recorded|1442 → 1442|1442 → 1442|111.63 → 111.63|12.40 → 12.40|
|20|Glare|1442 → 1442|1442 → 1442|119.91 → 119.91|15.74 → 15.74|
|20|Unequal exposure|1440 → 1442|1333 → 1442|119.97 → 123.21|0.04 partial → 17.90|
|20|Veil|1442 → 1442|1442 → 1442|115.89 → 115.00|15.47 → 13.76|

Every section 12 condition had one accepted step with length error over 200 mm for both Raw and Adaptive. None occurred on 20. Neither method accepted a step with length error over 1 m. The largest errors for Raw and Adaptive were 213.89 and 213.73 mm. The [interval table](transitions.csv) retains accepted and lost counts, recovery attempts, prefix lengths and common-prefix measurements.

A chord score can be good while bearing drifts. On the original images the paired 10 m bearing p95 was 9.747° on 12 and 3.575° on 20. Under the veil, bearing p95 improved from 13.461° to 12.641° and from 4.213° to 3.824°. Unequal exposure left no shared 10 m window with a known launch bearing. The unsigned turn comparison on paired consecutive 10 m legs gave p95 errors of 0.613° → 0.570° on 12 and 0.741° → 0.734° on 20. These local bends cannot recover absolute direction. Signed median chord errors stayed positive in every Raw and Adaptive condition.

## Sensitivity and independent arithmetic

Over the three disturbances, these are the fractions of all eligible windows within each error limit. The last column gives the mean after capping errors and assigning unsupported windows 250 mm. The penalty is arbitrary. A displayed 100.0% may reflect rounding.

|Section|Reader|50 mm|80 mm|100 mm|125 mm|150 mm|200 mm|Capped mean, mm|
|---|---:|---:|---:|---:|---:|---:|---:|---:|
|12|Raw|53.3%|77.8%|81.0%|81.6%|81.6%|81.6%|80.8|
|12|CLAHE|62.1%|94.7%|98.8%|99.4%|99.5%|99.5%|45.2|
|12|Switch|65.1%|95.1%|98.9%|99.4%|99.5%|99.5%|43.6|
|12|Adaptive|67.2%|95.7%|99.3%|100.0%|100.0%|100.0%|41.9|
|20|Raw|22.7%|61.5%|83.1%|94.2%|97.1%|97.5%|75.1|
|20|CLAHE|20.5%|57.8%|82.6%|95.6%|99.5%|100.0%|73.8|
|20|Switch|23.2%|62.3%|84.8%|96.7%|99.7%|100.0%|70.8|
|20|Adaptive|24.0%|63.5%|84.9%|96.4%|99.8%|100.0%|70.3|

Starting a non-overlapping sequence at each offset below gives another view of the 100 mm decision. Compare within a column. These sequences sample the same routes and remain correlated.

|Section|Reader|0 m|2 m|4 m|6 m|8 m|
|---|---:|---:|---:|---:|---:|---:|
|12|Raw|135/165|129/162|130/162|131/162|133/162|
|12|CLAHE|164/165|155/162|161/162|159/162|162/162|
|12|Switch|164/165|156/162|161/162|160/162|162/162|
|12|Adaptive|165/165|158/162|162/162|161/162|162/162|
|20|Raw|71/84|62/84|73/84|68/84|69/81|
|20|CLAHE|72/84|62/84|70/84|69/84|67/81|
|20|Switch|73/84|62/84|74/84|69/84|70/81|
|20|Adaptive|72/84|61/84|76/84|71/84|71/81|

The gain over Raw on 12 persists at every offset. On 20 the result reverses at the 2 m offset, where Adaptive gets 61 of 84 and Raw gets 62. The improvement on that section is small and depends on sampling.

**One secondary check failed.** Directly multiplying only the transforms inside each window reproduced all 48 support and success counts. On section 12 with the veil, Uniform's maximum differed by 1.01734 nanometres from the integrated result, exceeding the predeclared 1 nanometre limit. The [investigation](SENSITIVITY.md#observed-discrepancy) retains the failure and quantifies the effect of tiny accumulated rotation defects. See [all secondary measurements](sensitivity.csv).

## Single-thread cost

We timed four 16-interval clips per section across all four conditions in two counterbalanced method orders. Each number pair shows the two passes, 512 intervals each. We timed reader initialization, first input charged to the first interval, image conditioning, matching, recovery, estimation and observation recording. Archive decode, disturbance generation and survey scoring were outside the timer. Predictions agreed exactly across the two timed orders. The machine was an arm64 Mac with Python 3.11.15, NumPy 1.26.4 and OpenCV 4.11.0 reporting one thread. Other work on the machine can affect these wall times.

|Reader|Median, ms|p95|p99|Worst|Over 100 ms|
|---|---:|---:|---:|---:|---:|
|Raw|25.8 / 25.5|51.2 / 51.8|88.5 / 89.5|115.6 / 114.2|4 / 3|
|Uniform|25.2 / 26.3|69.7 / 65.5|111.8 / 104.7|122.9 / 117.6|14 / 12|
|CLAHE|27.3 / 28.1|46.5 / 45.7|97.8 / 100.7|126.4 / 116.2|5 / 6|
|Local|27.1 / 27.7|43.3 / 44.2|62.0 / 60.9|110.0 / 97.3|2 / 0|
|Switch|26.6 / 26.4|51.2 / 48.6|98.2 / 100.0|112.4 / 117.7|4 / 6|
|Adaptive|26.1 / 25.9|44.3 / 44.9|94.4 / 93.5|111.3 / 112.9|3 / 4|

Under unequal exposure, Raw p95 was 59.1 / 56.0 ms and Adaptive p95 was 41.5 / 41.5 ms. Under shared glare, Adaptive still exceeded 100 ms three times in each pass. On the unchanged images, Adaptive p95 rose from 39.4 / 40.5 ms to 40.2 / 42.6 ms. Local had lower overall p99 than Adaptive. These are replay costs. No rover latency or guaranteed frame rate was measured.

## Evidence identity

The same private manifests were verified before survey scoring and again during export. The full camera histories stay local. Public artifacts contain aggregates, the [reproduction code](README.md) and the following SHA-256 identities.

|Private artifact|SHA-256|
|---|---|
|Clock-check manifest|`46cafdb8d4c3b66608488432f1498a1e9f1dfdc32df050cc3ae262b321c48e9a`|
|Evaluation manifest|`2cd4a651aec10c7ef1ca6e93a791fc537a0f0683b7db727ea6e52be9c9976a7b`|
|Evaluation report|`4bf61e2b4a1023c457a9f03425b43e436a4ce8eed95b6d4788b09556caf55523`|
|Timing report|`54af4d65a53a4311d5564e591535d27dd8b5d5db77d406251974c3f87cdcaa63`|

The [separate stereo viewer](demo/README.md) uses original simulated imagery and renderer references. None of those frames enter this comparison.
