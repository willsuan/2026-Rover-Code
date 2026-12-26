# A one-pixel allowance restores measurements and can preserve a false answer

With separate one-pixel faults in the two outer eyes, the original grouped veto withdrew every accurate moved-camera registration. The bounded veto restored **125 / 99 accurate observations**, including **74 / 59 true confirmations**. It kept rejecting the large shared-reference error when the perimeter stayed fixed.

The same allowance retained **70 / 24 inaccurate registrations** in the smaller common-error control, including two false confirmations in the matched set. With the perimeter following the bad reference, it retained **9 / 4 false confirmations**. A pose surviving an uncertainty set is only one possible explanation. For a real sensor comparison, first check the angular indexing and the stability of the reference independently.

[Registered at `8784da3`](PROTOCOL.md), the comparison used a separate 44-start [pilot](PILOT_SHA256SUMS) before the bounded reviewer and its evaluation were fixed at `562f2ab`. This follow-up uses exactly the same 392 starts and the same hypothetical 224-pixel sensor as the [peripheral study](../edge_witness/RESULTS.md). An additional field of view, a stable surveyed edge and a known error bound have not been established on real hardware.

## Measurement checks

The evaluator repeated each physical transfer that had reached its terminal camera window. It compared the physical transfer and witness, applied force, contact, timing, jaw and final endpoint to the sealed records. It regenerated only the additional rays for the indexing experiment. Each of the 19 existing outer packets per observed start had to match its recorded digest and geometric decision. The first cell of every new 25-assignment table had to reproduce the earlier positive count, both contradictory group counts and the agreement count. A supplementary test compares every cell against explicit independent ray reprojection.

| Record | Matched | Shifted appearance | Non-target |
| --- | ---: | ---: | ---: |
| Original requests | 192 | 128 | 72 |
| Pre-motion holds | 67 | 28 | 72 |
| Wrong tools, mechanical refusals, other stops, losses or unintended contacts | 0 | 0 | 0 |
| Settled releases with measured terminal window | 125 | 100 | 0 |
| Settled within 5 mm | 80 | 63 | 0 |
| Original peripheral packets rechecked | 2,375 | 1,900 | 0 |
| Additional corrupted packets | 1,375 | 1,100 | 0 |

Counts below are **matched / shifted appearance**. A false hold withdraws a prior registration with at most 1 mm error on the survey disk. A true confirmation lost is counted separately. A correct classification can be made from an inaccurate registration. The paired effects use 4,000 whole-request bootstrap samples. Repeated assignments and alternate sensor readings are never counted as independent starts.

## Primary mixed fault

The first eye supplies the next column and the second eye the previous row. No actual offset is given to either reviewer. Moved is a genuine +0.015 rad lens displacement. Common is the matching apparent motion of the printed marks with biased encoder and held-angle records.

| Reading | Reviewer | True | False | Missed | Accepted | Inaccurate | False holds | True lost |
| --- | --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| Mixed, moved | Held request | 74 / 59 | 0 / 0 | 6 / 4 | 125 / 99 | 0 / 0 | 0 / 0 | 0 / 0 |
| Mixed, moved | Grouped | 0 / 0 | 0 / 0 | 80 / 63 | 0 / 0 | 0 / 0 | 125 / 99 | 74 / 59 |
| Mixed, moved | Bounded | 74 / 59 | 0 / 0 | 6 / 4 | 125 / 99 | 0 / 0 | 0 / 0 | 0 / 0 |
| Mixed, moved | Strict | 0 / 0 | 0 / 0 | 80 / 63 | 0 / 0 | 0 / 0 | 125 / 99 | 74 / 59 |
| Mixed, moved | Strict bounded | 0 / 0 | 0 / 0 | 80 / 63 | 0 / 0 | 0 / 0 | 125 / 99 | 74 / 59 |
| Mixed, common | Held request | 2 / 0 | 9 / 4 | 78 / 63 | 124 / 99 | 124 / 99 | 0 / 0 | 0 / 0 |
| Mixed, common | Grouped | 0 / 0 | 0 / 0 | 80 / 63 | 0 / 0 | 0 / 0 | 0 / 0 | 2 / 0 |
| Mixed, common | Bounded | 0 / 0 | 0 / 0 | 80 / 63 | 0 / 0 | 0 / 0 | 0 / 0 | 2 / 0 |
| Mixed, common | Strict | 0 / 0 | 0 / 0 | 80 / 63 | 0 / 0 | 0 / 0 | 0 / 0 | 2 / 0 |
| Mixed, common | Strict bounded | 0 / 0 | 0 / 0 | 80 / 63 | 0 / 0 | 0 / 0 | 0 / 0 | 2 / 0 |

The bounded veto reduced false holds by **65.10 percentage points** over all 192 matched requests, with a 95% interval from 58.32 to 71.88. The reduction was **77.34 points** [70.31, 84.38] over 128 shifted requests. True confirmations increased by 38.54 points [31.25, 45.31] and 46.09 points [37.50, 54.69]. This is recovery of prior observations. No motion changed.

The two strict methods withheld all eligible mixed-fault observations. On correctly indexed, genuinely shifted lenses, the ordinary strict rule had kept 58 / 58 true confirmations. The bounded strict rule kept none. At least one plausible index assignment left the original pose insufficiently contradicted. That makes the strict rule unsuitable as a general fallback for this fixture.

## Limits of the recovery

| Reading | Reviewer | True | False | Inaccurate | False holds |
| --- | --- | ---: | ---: | ---: | ---: |
| Moved | Grouped | 74 / 59 | 0 / 0 | 0 / 0 | 0 / 0 |
| Moved | Bounded | 74 / 59 | 0 / 0 | 0 / 0 | 0 / 0 |
| Moved | Strict bounded | 0 / 0 | 0 / 0 | 0 / 0 | 125 / 99 |
| Common | Grouped | 0 / 0 | 0 / 0 | 0 / 0 | 0 / 0 |
| Common | Bounded | 0 / 0 | 0 / 0 | 0 / 0 | 0 / 0 |
| Common | Strict bounded | 0 / 0 | 0 / 0 | 0 / 0 | 0 / 0 |
| Small common | Grouped | 0 / 0 | 0 / 0 | 0 / 0 | 0 / 0 |
| Small common | Bounded | 40 / 13 | 2 / 0 | 70 / 24 | 0 / 0 |
| Small common | Strict bounded | 0 / 0 | 0 / 0 | 0 / 0 | 0 / 0 |
| Mixed, small common | Grouped | 0 / 0 | 0 / 0 | 0 / 0 | 0 / 0 |
| Mixed, small common | Bounded | 0 / 0 | 0 / 0 | 0 / 0 | 0 / 0 |
| Mixed, small common | Strict bounded | 0 / 0 | 0 / 0 | 0 / 0 | 0 / 0 |
| Moving edge, common | Grouped | 2 / 0 | 9 / 4 | 124 / 99 | 0 / 0 |
| Moving edge, common | Bounded | 2 / 0 | 9 / 4 | 124 / 99 | 0 / 0 |
| Moving edge, common | Strict bounded | 0 / 0 | 0 / 0 | 0 / 0 | 0 / 0 |
| Mixed, edge and marks | Grouped | 0 / 0 | 0 / 0 | 0 / 0 | 0 / 0 |
| Mixed, edge and marks | Bounded | 2 / 0 | 9 / 4 | 124 / 99 | 0 / 0 |
| Mixed, edge and marks | Strict bounded | 0 / 0 | 0 / 0 | 0 / 0 | 0 / 0 |
| Moving edge, moved | Grouped | 0 / 0 | 0 / 0 | 0 / 0 | 125 / 99 |
| Moving edge, moved | Bounded | 0 / 0 | 0 / 0 | 0 / 0 | 125 / 99 |
| Moving edge, moved | Strict bounded | 0 / 0 | 0 / 0 | 0 / 0 | 125 / 99 |

* **Smaller shift.** On the 0.005 rad common error without extra angular corruption, the bounded veto admitted 36.46 points [29.69, 43.23] more inaccurate registrations matched and 18.75 points [12.50, 25.78] more shifted. It also restored 40 / 13 true confirmations. The two additional matched false confirmations correspond to +1.04 points [0.00, 2.60]. Adding the mixed indexing error happened to restore the original withdrawal in this particular configuration. There is no monotone protection against larger perturbations.
* **Correlated perimeter.** If the outline follows the shifted marks, all 124 / 99 accepted bad registrations survive the bounded veto, both with the original indexing and with mixed offsets. The correctly indexed case also defeats the original grouped veto. If the outline follows the genuinely moved lenses, both vetoes lose all 74 / 59 true confirmations. The moving-obstacle test alone leaves the outline fixed and the bounded veto still keeps the earlier 74 / 58 genuine confirmations.
* **Missing depth.** With neither peripheral eye, the bounded veto preserves the original bad Common observations and the accurate Moved observations alike. Strict bounded checking withdraws both. A lack of supportive range cannot establish sensor alignment.

## Different faults

| Reading | Reviewer | True | False | Inaccurate | False holds |
| --- | --- | ---: | ---: | ---: | ---: |
| Column, moved | Grouped | 0 / 0 | 0 / 0 | 0 / 0 | 125 / 99 |
| Column, moved | Bounded | 74 / 59 | 0 / 0 | 0 / 0 | 0 / 0 |
| Column, moved | Strict bounded | 0 / 0 | 0 / 0 | 0 / 0 | 125 / 99 |
| Row, moved | Grouped | 0 / 0 | 0 / 0 | 0 / 0 | 125 / 99 |
| Row, moved | Bounded | 74 / 59 | 0 / 0 | 0 / 0 | 0 / 0 |
| Row, moved | Strict bounded | 52 / 55 | 0 / 0 | 0 / 0 | 40 / 8 |
| Opposite, moved | Grouped | 0 / 0 | 0 / 0 | 0 / 0 | 125 / 99 |
| Opposite, moved | Bounded | 74 / 59 | 0 / 0 | 0 / 0 | 0 / 0 |
| Opposite, moved | Strict bounded | 0 / 0 | 0 / 0 | 0 / 0 | 125 / 99 |
| Diagonal, moved | Grouped | 0 / 0 | 0 / 0 | 0 / 0 | 125 / 99 |
| Diagonal, moved | Bounded | 74 / 59 | 0 / 0 | 0 / 0 | 0 / 0 |
| Diagonal, moved | Strict bounded | 61 / 59 | 0 / 0 | 0 / 0 | 25 / 0 |
| Double, moved | Grouped | 0 / 0 | 0 / 0 | 0 / 0 | 125 / 99 |
| Double, moved | Bounded | 0 / 0 | 0 / 0 | 0 / 0 | 125 / 99 |
| Double, moved | Strict bounded | 0 / 0 | 0 / 0 | 0 / 0 | 125 / 99 |

Opposite reverses both signs. Diagonal and double are outside the registered uncertainty set. A two-column offset defeated the recovery completely. The tested diagonal offset still allowed the bounded rule to keep every accurate moved observation. This does not identify the true offset. A single plausible interpretation suffices to prevent a universal veto. On the large Common error with a stationary perimeter, all these faults still allowed grouped and bounded to reject the inaccurate observations.

## Paired examples and runtime

The exported [example tables](README.md#replay-a-single-packet) use the same order for all 25 assignments. All examples were selected after scoring.

* **Matched 130** settled 0.128 mm from the goal. Under mixed indexing and a real camera shift, the originally interpreted correction conflicted with 17 spatial groups. Across assignments the range was 0 to 65 groups. Bounded retained the true confirmation. Under a two-column error, even the smallest conflict count was 25 and it withdrew the result.
* **Matched 168** settled 11.981 mm from the goal. With the stationary outline, all 25 assignments contradicted the false reference with at least 48 groups. When the outline followed the marks, the minimum fell to zero. The bounded veto no longer caught the false confirmation. The original [static replay](../static_witness/RESULTS.md) shows this same start under the separate moving-obstacle control.

Using one CPU thread, 100 interleaved measurements after warmup and prepared geometry, the fixed and bounded checks on mixed 130 took 0.190 and 1.547 ms median, respectively. Their p95 values were 0.322 and 2.100 ms. Including packet read and validation, the medians were 0.506 and 1.793 ms. On Common 168 the decoded medians were 0.241 and 1.829 ms. The host, synthetic exposures and fixed rays limit the relevance of these times. They exclude the original optical decision, image acquisition, calibration and one-time preparation.

After following the [reproduction steps](README.md#reproduce-the-paired-study), check the [result digests](SHA256SUMS).

```sh
manifest="$PWD/experiments/edge_index/SHA256SUMS"
(cd "$i" && shasum -a 256 -c "$manifest")
```
