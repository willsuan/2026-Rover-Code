# Most stereo rotations can be discarded without changing the measured pose

All **273 complete optical reviews** matched the original serialized measurements, including refusals and uncertainty. On 125 matched, nominal release windows, the restricted cached search saved **16.65 ms mean CPU** against the previous cached implementation, with a paired 95% interval from 16.40 to 16.88 ms. The uncached version used only 0.13 ms more on average and avoided roughly 36 MB of interpolation data. It is the practical choice to test first.

The [comparison](PROTOCOL.md) was registered at `73ce09c`. The implementation and evaluation were frozen at `c164958` after a separate 44-start [pilot](PILOT_SHA256SUMS). The regenerated [original 392 requests](../static_witness/RESULTS.md) are an execution audit. They provide no new independent manipulation outcomes.

## What was kept

Each independent eye still uses every one of its 90 coarse rotations. The reduction applies only to the combined image. Across 225 nominal releases, it retained **664 of 20,250 fused rotations**. All fine rotations, subpixel interpolation and edge fitting were unchanged. The winning heading alone is insufficient because the score of a distant alternative affects both rejection and uncertainty.

| Nominal inputs | Matched | Shifted appearance | Non-target |
| --- | ---: | ---: | ---: |
| Requests | 192 | 128 | 72 |
| Earlier holds | 67 | 28 | 72 |
| Measured releases | 125 | 100 | 0 |
| Physically within 5 mm | 80 | 63 | 0 |
| True confirmations | 76 | 57 | 0 |
| False confirmations | 0 | 0 | 0 |
| Ambiguous intervals | 8 | 10 | 0 |
| Outside intervals | 41 | 33 | 0 |
| Fused rotations kept, min / median / p95 / max | 1 / 3 / 5 / 7 | 1 / 3 / 6 / 7 | — |

The earlier physical records contained no wrong-tool proposal, unintended contact, loss or mechanical refusal. The observer in this audit is the original optical and slide reader before any correction by external references.

On the first eight measured releases in each target group, the single-camera shift gave 16 disagreements and loss of the second eye gave 16 unavailable measurements. Missing support suppressed the reduction. The two-camera shift left 16 available measurements, **one falsely confirmed**. On shifted-appearance start 5 the true endpoint missed by 7.886 mm while the shared 8 mm error yielded 3.045 ± 0.370 mm. Every implementation reproduced this result. Independent [reference evidence](../static_witness/README.md) remains important.

## Numerical audit

For each of 257 supported searches, including the 32 shift controls, a separate calculation used the original full 301 × 301 rotation at every heading. It checked all exact retained scores and every omitted maximum. The 16 unsupported controls also matched exhaustively.

* The active reductions retained 761 of 23,130 fused angles. The audit checked 75,149,370 fused scores in all.
* Averaging the eye scores directly differed at 72,778,936 positions. The largest absolute error was 0.00001140 on shifted-appearance start 80. The fixed allowance was 0.05. The closest excluded peak remained 0.05001511 below the geometric lower bound on matched start 117.
* Directly substituting the mean changed 245 serialized measurements and 232 numerical radii. The largest ambiguity-gap error was 0.00000387. The winning locations, statuses and interval decisions happened to agree here. This shortcut still fails the exact measurement criterion.
* Estimating only to discard angles, then scoring every retained angle from the fused image, reproduced every measurement exactly. The numerical envelope is an assumption about the tested arithmetic. Rechecking retained angles during a fast call cannot expose an error unique to an omitted rotation.

The two [standalone traces](README.md#read-a-score-trace) retain 16°, 20° and 24° in the fused search. The leading heading is 20° for both. A post-release force changes the settled confirmation to an outside measurement. The measured witnesses that establish the cutoff move with the sensed position. Those development examples are separate from the 273 reviews.

## Timing and memory

Median / 95th percentile milliseconds on one host CPU thread. The timed path begins with decoded camera, slide and target inputs and ends with the complete measurement and combined decision. Methods ran in rotating order on the same window after warmup. Controls, rendering, file reads, camera acquisition and the separate exhaustive score audit are excluded.

| Cohort and clock | Original | Prefix | Previous cache | Restricted prefix | Restricted cache |
| --- | ---: | ---: | ---: | ---: | ---: |
| Matched CPU | 109.82 / 117.94 | 89.59 / 96.15 | 89.40 / 96.17 | 72.82 / 78.23 | 72.49 / 79.08 |
| Matched wall | 110.41 / 119.28 | 90.07 / 97.07 | 89.95 / 97.08 | 73.16 / 78.99 | 72.93 / 79.82 |
| Shifted CPU | 110.50 / 126.97 | 90.29 / 103.11 | 90.03 / 101.08 | 73.31 / 84.19 | 72.86 / 82.32 |
| Shifted wall | 111.27 / 128.12 | 91.03 / 103.97 | 90.63 / 102.05 | 73.78 / 84.84 | 73.32 / 82.99 |

Against the previous cache, the restricted cached implementation saved 17.37 ms mean CPU [16.78, 18.04] under appearance shift. Against the original full search it saved 37.53 ms [37.22, 37.86] matched and 38.89 ms [38.29, 39.51] shifted. The restricted prefix saved 16.52 ms [16.18, 16.84] matched and 16.87 ms [16.33, 17.45] shifted against the previous cache. Intervals use 4,000 resamples of paired whole starts. Both restricted variants beat the previous cache on all 225 nominal CPU comparisons.

The new variants were much closer to each other. The restricted cached search used more CPU than the restricted prefix on **46 of 125** matched and **33 of 100** shifted windows. Its mean advantage was 0.13 ms and 0.50 ms respectively. Prefix transforms took 0.30 ms CPU to initialize and used 4,320 bytes. The cache took 128.07 ms and 35,808,480 bytes. Both restricted variants retain two independent coarse arrays, 2,339,280 bytes combined, and a temporary mean array of 1,169,640 bytes in addition to the fused table. These are array sizes, excluding object and workspace overhead. Flat score surfaces can retain every angle. The timing distributions and exact agreement apply to the checked host and builds.
