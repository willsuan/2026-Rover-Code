# A distant bearing constrains camera drift

**The camera-only Joint update passed all 14 declared checks on each of two previously studied pushcart sections.** Across 557.10 m on section 12, horizontal RMS fell from 20.008 to 2.855 m. The endpoint fell from 43.941 to 4.937 m. On section 20, covering 290.63 m, the horizontal errors fell from 7.321 to 1.207 m RMS and from 12.395 to 1.917 m at the endpoint. Both comparisons keep the original factory calibration. The result depends on seeing distant texture. With artificial glare the endpoint on 12 still missed by **37.035 m**.

[Protocol](PROTOCOL.md) · [Development choice](SELECTION.md) · [All comparisons](comparisons.csv) · [Errors by travel interval](profile.csv)

## What was tested

These are the [University of Toronto Devon Island pushcart recordings](https://asrl.utias.utoronto.ca/datasets/devon-island-rover-navigation/rover-traverse.html) described by Furgale, Carle, Enright and Barfoot, 2012. Both sections were previously used to assess stereo and camera scale and in the [independent direction study](../sky/PROTOCOL.md). Section 20 also appeared in an [earlier position anchor and scale experiment](../anchors/RESULTS.md). This is a retrospective comparison. The [angular choice](SELECTION.md) used only 22, 08 and 21 and was committed before the new forecasts on 12 and 20.

Each camera received exactly the same recorded or artificially altered images as its paired control. Neither sun nor tilt observations enter this test. The published launch orientation determines the map axes **at scoring only**. No survey registration, landmark map or future image is used by the estimator. Each calculation starts at the measured launch location. Uncertain launch heading in a real application would introduce additional error.

### Factory calibration

Each pair compares the unchanged [adaptive camera](../exposure_transfer/README.md) to that camera with Joint. All errors except the last column are in metres. The final column gives p95 absolute heading error of horizontal chords spanning at least 10 m of surveyed travel, in degrees.

| Section | Images | Applied / opportunities | Horizontal RMS | Horizontal end | Spatial end | Bearing p95 |
|---|---|---:|---:|---:|---:|---:|
| 12 | Recorded | 303 / 342 | 20.008 → 2.855 | 43.941 → 4.937 | 57.206 → 5.416 | 9.747 → 0.939 |
| 12 | Glare | 100 / 342 | 24.967 → 16.338 | 54.883 → 37.035 | 62.546 → 40.727 | 12.405 → 9.080 |
| 12 | Unequal | 131 / 342 | 24.514 → 14.306 | 53.970 → 32.616 | 64.594 → 38.414 | 12.205 → 7.999 |
| 12 | Veil | 133 / 342 | 26.624 → 15.339 | 58.061 → 33.936 | 77.651 → 44.790 | 12.641 → 7.869 |
| 20 | Recorded | 173 / 175 | 7.321 → 1.207 | 12.395 → 1.917 | 12.563 → 1.945 | 3.575 → 0.341 |
| 20 | Glare | 110 / 176 | 9.315 → 5.577 | 15.740 → 9.215 | 15.760 → 9.227 | 4.506 → 2.470 |
| 20 | Unequal | 105 / 175 | 10.375 → 4.438 | 17.902 → 7.780 | 17.903 → 7.781 | 5.460 → 2.558 |
| 20 | Veil | 158 / 174 | 8.192 → 2.092 | 13.757 → 3.360 | 13.846 → 3.373 | 3.824 → 0.883 |

On recorded 12, the error in the angle between 10 m legs starting 100 m apart fell from 2.441° to 0.617° at p95. On 20 this fell from 2.195° to 0.400°. These comparisons are invariant to launch heading. The horizontal and bearing improvements go beyond a favorable alignment of an endpoint.

Many of the matched bearings have very little stereo shift. Summing `info.below_two` and `info.tracked` over the private recorded events **before** the final fit gives 13,928 of 15,415 matches below two pixels of disparity on 12 and 12,293 of 16,148 on 20. This diagnostic includes signed estimates below zero and repeated observations. It does not count unique landmarks. The matcher has no two-pixel eligibility rule.

Across the three artificial views the arithmetic mean horizontal RMS dropped from 25.368 to 15.328 m on 12 and from 9.294 to 4.036 m on 20. The means of their bearing p95 values fell from 12.417° to 8.316° and 4.597° to 1.970°. All individual conditions improved in horizontal RMS, endpoint and bearing p95. The three stresses reuse each physical sequence. They do not represent independent sites or measured rates of bad weather.

### Failure on short distances and interrupted tracks

All 2,765 steps on 12 and 1,442 steps on 20 remained accepted. No step had a length error over one metre. The rotation correction left each local displacement unchanged. It still changed the sum of displacements over a curved path.

* The **10 m chord tail worsened in every comparison**. The largest p95 increase was 1.145 mm, on recorded 12. The 25 m p95 rose by up to 4.270 mm. The largest median 10 m increase was 0.226 mm under veil on 20. These changes stayed inside the declared limits.
* On recorded 12, the number of 10 m windows within 100 mm fell from 2,700 to 2,698 of 2,714. On recorded 20 it fell from 1,104 to 1,101 of 1,220. Overlapping windows share most of the same movements. Directional accuracy and chord accuracy answer different questions.
* Glare on 12 left 237 of 342 intervals without enough well-distributed tracks. A further five failed the robust consistency check. The visual estimate continued in all 242 cases without an added direction correction. Of 100 updates, 15 reached the clip limit. On the unaltered images just 34 spans lacked support and five failed consistency. A refusal prevents one questionable turn from entering the path. It also leaves the original drift uncorrected.

### Same distance multiplier on both cameras

The secondary [rig calibration](../path_fit/README.md) of 0.9944908845210132 used original measurements from 22, 08 and 21 only. It did not set the decision. This diagnostic scales the entire estimate after computing the angular updates from the original camera displacements. The angular comparisons are identical.

| Recorded section | Horizontal RMS m | Horizontal endpoint m | Spatial endpoint m |
|---|---:|---:|---:|
| 12 | 19.849 → 2.609 | 43.528 → 4.379 | 56.790 → 4.885 |
| 20 | 7.213 → 0.279 | 12.239 → 0.449 | 12.412 → 0.574 |

Section 20 is a favorable example. Under glare, scaled Joint horizontal endpoints were 36.546 m on 12 and 8.989 m on 20. Neither the calibration nor the demonstrated benefit transfers automatically to a CU rover, a different camera, an unfamiliar landscape or a different launch orientation. Keep Joint as a candidate for independent recorded testing alongside the unmodified camera.

## A graphable failure case

The [travel profile](profile.csv) groups all observations into adjacent 25 m bins with the last partial bin merged. All rows use factory calibration. On recorded 12 the unmodified method actually has **less horizontal RMS in both first bins**. From 0 to 25 m the comparison is 0.045 → 0.077 m. From 25 to 50 m it is 0.175 → 0.238 m. Correcting a distant bearing need not help an already short, accurate traverse.

Between 250 and 275 m the errors are 9.464 → 2.087 m on the recorded images, with 13 of 16 angle updates accepted. Under simulated glare on that same stretch, only five of 16 survive, leaving 11.895 → 7.187 m. Between 500 and 525 m glare permits **no updates out of 15**. Error accumulated earlier in the journey persists. In the final bin the recorded comparison is 41.982 → 4.831 m and the glare comparison is 52.387 → 35.152 m. These bin errors always refer to launch, with no fresh alignment.

## Incremental runtime and repeatability

On a shared arm64 machine with one CPU worker the streaming angular correction processed 16,828 increments in each of two route orders. These include repeats of the same terrain under different image conditions. Both orders matched every emitted motion and each decision count. The 2,068 opportunities include all refusals. Times in milliseconds begin after the conditioned pair and original camera motion are available. The original stereo estimator, image preparation, input reading, path integration and scoring are excluded.

| Steps | Mean, first / reverse | Median | p95 | Peak |
|---|---:|---:|---:|---:|
| All | 3.591 / 3.556 | 0.053 / 0.051 | 29.960 / 29.689 | 167.876 / 46.271 |
| Angular opportunities | 28.836 / 28.563 | 28.883 / 28.766 | 36.626 / 36.274 | 167.876 / 46.271 |
| Between opportunities | 0.054 / 0.052 | 0.048 / 0.046 | 0.104 / 0.099 | 0.294 / 0.273 |

A small mean hides the cost of a full matching frame. The 168 ms outlier matters in a synchronous control loop. No device deadline has been tested. Both extractions of every track matched exactly. Regenerating the forecasts and re-scoring the paired survey results reproduced the records below. A separate public arithmetic check recovers each horizontal RMS from grouped error totals.

| Record | SHA-256 |
|---|---|
| Angular correspondences | `7fbea05f4d9171a4aa4938a9b875a1285662df16e217bc2b6c31001b06ba87d1` |
| Forecast manifest | `822e618d63c5a88d4992c7d891238beed3dd1e819fc1e60f26a26f9973b6a11b` |
| Score report | `07769e17ea727d3dea4faa846032783526fd109f74e35d968ca66b28506216b5` |
| Comparisons | `113bdc43c275fab5ec3397a2b026856e022865234a6a7843f74cd14bb961e420` |
| Grouped profile | `b4f7ae6a0eebc1038372c8bf0b9a979a27852130c2ce00944a061a5ef37c162f` |
| Timing sample | `1c9824f23fbc0f24b54235581eaa379ccf55497752d94dec80cb2682f346ea64` |
