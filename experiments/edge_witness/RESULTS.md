# A fixed edge can expose shared errors, if visible

The simulated 224-pixel stream exposed every accepted bad registration in the main shared-error test. The grouped veto withheld **9 of 9 matched and 4 of 4 shifted false confirmations**. Under a genuine lens rotation it kept all **74 and 59 true confirmations**. Its benefit disappeared when the outline moved with the false reference. An indexing error of one pixel also cost every true confirmation under real lens motion.

These are conditional results. The original 160-pixel simulated sensors cannot see a boundary in this fixture. Nothing in this comparison establishes additional native coverage or a sufficiently stable edge on a rover.

The [wider-field protocol](PROTOCOL.md) at `bd02185` preceded the original test runs. The measured survey, five widths, decision rules and paired software were fixed at `6df86f6` after unscored development on a separate 44-start [pilot](PILOT_SHA256SUMS). The comparison uses the **same 392 starts** as [the static-depth review](../static_witness/RESULTS.md).

## How much extra view?

The [analytic check](aperture.json) gives the first even square width reaching any support boundary under the ideal camera geometry. The center column below uses the most extreme pixel centers. The boundary column includes the half-pixel sensor border. The yaw range is ±0.020 rad about the fixture base. Those columns describe the first possible intersection at any yaw in the interval. Observing enough of an edge to fit it requires additional coverage.

| Eye | Nominal boundary | Nominal center | Any tested yaw, boundary | Any tested yaw, center | Least clearance at 160 |
| --- | ---: | ---: | ---: | ---: | ---: |
| First | 172 | 174 | 170 | 172 | 26.97 mm |
| Second | 184 | 186 | 178 | 178 | 40.53 mm |

This exact rectangular calculation is consistent with the earlier, more conservative [motion bound](../static_witness/FIELD.md). The original angular crop cannot see the perimeter in any tested pose.

| Width | Full angle per axis | Added pixels per eye | Retained first / second | Sparse five-frame range bytes | Measured sides |
| --- | ---: | ---: | ---: | ---: | --- |
| 160 | 48.40° | 0 | 0 / 0 | 0 | None |
| 192 | 56.68° | 11,264 | 757 / 206 | 19,260 | −x, +y |
| 208 | 60.59° | 17,664 | 1,379 / 914 | 45,860 | −x, +y |
| 224 | 64.36° | 24,576 | 1,974 / 2,738 | 94,240 | −x, +x, +y |
| 256 | 71.44° | 39,936 | 3,110 / 5,513 | 172,460 | −x, +x, +y |

At 224 the fixed sparse rays use 9.59% of the added field. Five frames of all added depth samples from both eyes would occupy 983,040 bytes at 32 bits each. The sparse packet also carries an 18,848-byte ray list and metadata. Savings before transmission would require access to the right subset at the source. The experiment renderer evaluates a union of 9,761 rays per exposure across all widths and shift controls. That extra union is not required to review a single width.

The [empty survey](survey.json) measured the three 224 limits within 0.023 mm of the true fixture dimensions. This unusually close agreement is a property of the **ideal pinhole setup**, known support plane, extensive sampling and exactly aligned axes. The [analytic box check](audit.json) covered 399,360 calibration rays. Across the pilot another 7,027,920 scalar intersections were checked for missed nearer box surfaces. All 3,126,610 pilot rays labeled as hitting a box agreed with the independent box calculation at the measured precision. The standalone reviewer receives no ray labels.

## Denominators

The matched set has 192 requests, 67 pre-motion holds, 125 completed releases and 80 settled hits within 5 mm. Shifted appearance has 128 requests, 28 holds, 100 completed releases and 63 hits. All 72 non-target requests were held. There were no wrong-tool proposals, mechanical refusals, additional stops, losses or unintended contacts in these simulated starts. No veto changed a physical result.

The paired counts below are **matched / shifted appearance**. A true or false confirmation is defined against the same 5 mm physical endpoint test as before. Registration error uses the worst point on the 250 mm survey disk. An inaccurate accepted observation has more than 1 mm of error. A false hold withdraws an earlier registration with at most 1 mm of error. A true confirmation lost can instead come from an inaccurate registration that happened to classify the outcome correctly.

## Primary comparison at 224 pixels

| Reading | Reviewer | True | False | Missed | Accepted | Inaccurate | False holds | True lost |
| --- | --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| Common | Held request | 2 / 0 | 9 / 4 | 78 / 63 | 124 / 99 | 124 / 99 | 0 / 0 | 0 / 0 |
| Common | Static ranker | 2 / 0 | 1 / 2 | 78 / 63 | 56 / 43 | 56 / 43 | 0 / 0 | 0 / 0 |
| Common | Grouped | 0 / 0 | 0 / 0 | 80 / 63 | 0 / 0 | 0 / 0 | 0 / 0 | 2 / 0 |
| Common | Strict | 0 / 0 | 0 / 0 | 80 / 63 | 0 / 0 | 0 / 0 | 0 / 0 | 2 / 0 |
| Common | Hybrid | 0 / 0 | 0 / 0 | 80 / 63 | 0 / 0 | 0 / 0 | 0 / 0 | 2 / 0 |
| Common | Strict hybrid | 0 / 0 | 0 / 0 | 80 / 63 | 0 / 0 | 0 / 0 | 0 / 0 | 2 / 0 |
| Moved | Held request | 74 / 59 | 0 / 0 | 6 / 4 | 125 / 99 | 0 / 0 | 0 / 0 | 0 / 0 |
| Moved | Static ranker | 74 / 59 | 0 / 0 | 6 / 4 | 124 / 99 | 0 / 0 | 1 / 0 | 0 / 0 |
| Moved | Grouped | 74 / 59 | 0 / 0 | 6 / 4 | 125 / 99 | 0 / 0 | 0 / 0 | 0 / 0 |
| Moved | Strict | 58 / 58 | 0 / 0 | 22 / 5 | 93 / 96 | 0 / 0 | 32 / 3 | 16 / 1 |
| Moved | Hybrid | 74 / 59 | 0 / 0 | 6 / 4 | 124 / 99 | 0 / 0 | 1 / 0 | 0 / 0 |
| Moved | Strict hybrid | 63 / 59 | 0 / 0 | 17 / 4 | 103 / 98 | 0 / 0 | 22 / 1 | 11 / 0 |

* Relative to held-request review, grouped changed false confirmations on Common by **−4.69 percentage points** [−7.81, −2.08] matched and **−3.125 points** [−6.25, −0.78] shifted. Inaccurate registrations changed by −64.58 points [−70.83, −57.81] and −77.34 points [−84.38, −69.53]. These are 4,000 paired whole-request bootstrap intervals at 95%.
* The two true matched confirmations lost on Common had inaccurate registrations. With the smaller 0.005 rad common shift, grouped withdrew 123 / 99 inaccurate registrations, including 70 / 53 true and 4 / 1 false confirmations. No veto re-estimates an endpoint. A large reduction in false confirmations can come from losing all affected observations.
* The single-point and grouped tests had identical outcomes on all 224-pixel conditions. These data do not establish a benefit for grouping on this fixture. The sensor hypothesis and the location of the reference provided the main improvement.
* Nominal retained 76 / 57 true confirmations and zero false ones. The earlier held-request check had already withheld every affected Coupled reading. With both peripheral eyes missing, grouped reproduced the earlier decision exactly. The strict rule withheld all 125 / 99 eligible Moved readings.

## Width and visibility

| Width | Grouped false, common | Grouped inaccurate, small common | Strict true, moved | Strict false holds, moved | Strict false, outline follows marks |
| --- | ---: | ---: | ---: | ---: | ---: |
| 160 | 9 / 4 | 123 / 99 | 0 / 0 | 125 / 99 | 0 / 0 |
| 192 | 0 / 0 | 8 / 0 | 48 / 50 | 47 / 15 | 8 / 4 |
| 208 | 0 / 0 | 0 / 0 | 48 / 50 | 47 / 15 | 8 / 4 |
| 224 | 0 / 0 | 0 / 0 | 58 / 58 | 32 / 3 | 8 / 4 |
| 256 | 0 / 0 | 0 / 0 | 74 / 59 | 0 / 0 | 9 / 4 |

All four extended widths retained the original true confirmations on Moved under grouped. The 192-pixel version was enough for the larger common error in this fixture. At that width the single-point check retained one inaccurate matched reading on Small common, while grouped retained eight. The same single-point rule withdrew 125 accurate matched observations on the column-offset Moved challenge, compared with 121 under grouped.

On Common at 224, either eye alone allowed grouped to catch all affected readings. Requiring positive corroboration over the first eye alone kept only 52 / 55 true confirmations on Moved. The second eye alone kept none under that requirement. Field coverage is directional. More pixels increase the chance of witnessing a discriminating edge, without resolving whether the edge itself is reliable.

## Correlated motion and registration error

| Reading | Reviewer | True | False | Inaccurate | False holds |
| --- | --- | ---: | ---: | ---: | ---: |
| Moving landmark, common | Held request | 2 / 0 | 9 / 4 | 124 / 100 | 0 / 0 |
| Moving landmark, common | Grouped | 0 / 0 | 0 / 0 | 0 / 0 | 0 / 0 |
| Moving landmark, common | Strict | 0 / 0 | 0 / 0 | 0 / 0 | 0 / 0 |
| Moving landmark, common | Hybrid | 0 / 0 | 0 / 0 | 0 / 0 | 0 / 0 |
| Moving landmark, moved | Held request | 74 / 58 | 0 / 0 | 0 / 0 | 0 / 0 |
| Moving landmark, moved | Grouped | 74 / 58 | 0 / 0 | 0 / 0 | 0 / 0 |
| Moving landmark, moved | Strict | 58 / 57 | 0 / 0 | 0 / 0 | 32 / 3 |
| Moving landmark, moved | Hybrid | 35 / 22 | 0 / 0 | 0 / 0 | 68 / 55 |
| Moving edge, common | Held request | 2 / 0 | 9 / 4 | 124 / 99 | 0 / 0 |
| Moving edge, common | Grouped | 2 / 0 | 9 / 4 | 124 / 99 | 0 / 0 |
| Moving edge, common | Strict | 2 / 0 | 8 / 4 | 89 / 97 | 0 / 0 |
| Moving edge, common | Hybrid | 2 / 0 | 1 / 2 | 56 / 43 | 0 / 0 |
| Moving edge, moved | Held request | 74 / 59 | 0 / 0 | 0 / 0 | 0 / 0 |
| Moving edge, moved | Grouped | 0 / 0 | 0 / 0 | 0 / 0 | 125 / 99 |
| Moving edge, moved | Strict | 0 / 0 | 0 / 0 | 0 / 0 | 125 / 99 |
| Moving edge, moved | Hybrid | 0 / 0 | 0 / 0 | 0 / 0 | 125 / 99 |

Moving the obstacle changed the original central measurements in 104 / 84 captures. None of the added sparse outer depth packets changed in those trials. The perimeter remained independent under that intervention. Combining the two vetoes still lost true confirmations when a moving obstacle contradicted the genuine lens shift. Moving the outline instead changed every added packet and reversed the failure pattern. Even at 256 pixels, the strict rule kept all 9 / 4 false confirmations when the perimeter moved with the bad markers.

For both the one-row and one-column indexing errors at 224, grouped rejected all eligible shared-error observations **and** all accurately registered genuine-shift observations. The [separately registered bounded comparison](../edge_index/PROTOCOL.md) tests how much of that loss can be recovered without revealing the true index.

## Replay and CPU cost

The [replay](README.md#packet-and-overlay) selects matched start **98**. It was a 9.340 mm physical miss, recorded as a 1.908 mm estimate with the false reference. The original depth test could find no stationary source feature. Under the hypothetical 224-pixel view, 2,292 positive rays yielded zero conflicting groups under the reported pose and 66 under the bad correction. With the outline following the marks, that changed to five under the reported pose and zero under the bad correction. The misleading observation passed even the strict peripheral check.

The benchmark ran 100 interleaved repetitions after warmup on a single CPU thread with the measured angular map precomputed. On Common the added check took 0.228 ms median and 0.479 ms p95 with decoded input. Including packet read and validation, it took 0.454 and 0.803 ms. On Moved the corresponding values were 0.197 and 0.341 ms decoded, 0.414 and 0.759 ms with decoding. These timings exclude depth generation, transmission, the original sensor review and initial calibration. They are measurements on a development host.

Check the deterministic report and replay against the [manifest](SHA256SUMS) after following the [reproduction steps](README.md#reproduce).

```sh
manifest="$PWD/experiments/edge_witness/SHA256SUMS"
(cd "$e" && shasum -a 256 -c "$manifest")
```
