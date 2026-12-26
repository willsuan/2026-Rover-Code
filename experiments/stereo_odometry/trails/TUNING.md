# Timing and correspondence choices before testing

[Protocol](PROTOCOL.md) · [Prior stereo window](../window/DECISION.md)

First try to save time by carrying features across frames. Pyramidal optical flow with a reverse check, a right-eye check, fresh descriptor fallback and exact shared feature keys was fast on the 432-pair development section 22. It also made the 10 m estimates worse. Initializing with the previous displacement did not repair that. The larger flow variant disabled the right-eye check, lost two intervals and more than doubled the tail error. Discard all three.

A more promising alternative was to shrink only feature detection and description. Match the normalized square roots of the descriptors. Scale the keypoints back to original pixel centers using the actual width and height ratios. Find disparity on the full images. This changes the positions, scale and number of features entering estimation, so it is a new candidate requiring independent testing.

## Development section 22

Errors below are absolute differences between measured and estimated endpoint separations across connected windows spanning at least 10 m, in millimeters. Pooled windows overlap. These are selection numbers only.

| Method | Accepted | Median | 95th percentile |
|---|---:|---:|---:|
| Original 1,150-feature stereo window | 432 | 66.63 | 117.44 |
| Carried tracks, 212 fallback calls | 432 | 73.19 | 126.34 |
| Motion seed, 117 fallback calls | 432 | 75.67 | 133.83 |
| Motion seed, 550 tracks, 19 px window, one eye, 28 fallback calls | 430 | 103.74 | 355.22 |
| Full, 650 features, original correlation | 432 | 65.67 | 117.07 |
| Full, 750 features, two octave layers, precise upscaling | 432 | 81.37 | 130.83 |
| Full, 1,150 features, four fractional bits | 432 | 66.46 | 117.44 |
| 7/8, 900 features | 432 | 67.03 | 115.29 |
| 3/4, 900 features, original correlation and precise upscaling | 432 | 76.30 | 132.56 |
| 3/4, 900 features, original correlation | 432 | 60.74 | 114.66 |
| 3/4, 900 features | 432 | 60.74 | 114.96 |
| 3/4, 900 features, continuous patch interpolation | 432 | 60.66 | 114.60 |
| 5/8, 900 features | 432 | 60.34 | 115.80 |
| 5/8, 900 features, continuous patch interpolation | 432 | 60.49 | 115.75 |
| 5/8, 750 features, original correlation | 432 | 56.07 | 112.90 |
| **5/8, 750 features** | **432** | **56.28** | **112.82** |
| 9/16, 900 features | 432 | 61.12 | 126.13 |
| 1/2, 900 features | 430 | 56.90 | 113.24 |
| 7/16, 900 features | 425 | 58.39 | 124.83 |

Unless specified otherwise, the descriptor alternatives use area resampling, three octave layers, no precise upscaling and four fractional bits in the normalized correlation. The default peak interpolation fits a parabola to three neighboring scores. A second mode normalizes a linear combination of neighboring patches and solves for its best fractional position. Its additional expense brought inconsistent changes. Discard it for the main study.

## Frozen camera path

Select 5/8 with a 750-feature budget, the compiled correlation kernel and the existing sparse solver. Keep the same 11 × 11 support, 128 px search cap, 0.72 correlation floor, 0.055 uniqueness margin, 0.015 curvature floor and positive-depth test. The new fixed-point sampling keeps fractional bilinear intensities. It can disagree with the earlier rounded OpenCV patches. A second comparison against the previous patch implementation with the same reduced detector changed the development medians on sections 22, 21 and 08 by +0.21, +0.01 and −0.07 mm respectively. Retain the full-image patch query to preserve the original camera model.

Allow a single full-resolution detection retry if fewer than 36 original matches or 20 finite next disparities remain. Compare the pair of counts (finite next, total), prefer greater support lexicographically and retain the initial result on ties. The retry uses the same four-bit patch sampler. Carry neither detection state across clock gaps. This rule never consults the survey, a future frame or the pose residual. Report the number of attempts and substitutions and include their times. A fallback cannot hide an unaccepted interval.

## Selection record

Replay the chosen settings on all three development sections. Both methods accepted the same 2,997 intervals out of 3,003. The reduced reader made zero full-resolution retries. The table shows millimeters of absolute 10 m chord error with factory calibration on the paired windows. The final two columns show what happens to the respective medians with the optional multiplier.

| Section | Paired windows | Original median / p95 | Reduced median / p95 | Original adjusted | Reduced adjusted |
|---|---:|---:|---:|---:|---:|
| 22 | 349 | 66.63 / 117.44 | 56.28 / 112.82 | 15.95 | 20.71 |
| 21 | 609 | 61.06 / 110.72 | 57.73 / 104.34 | 18.59 | 19.11 |
| 08 | 1,414 | 60.88 / 90.48 | 52.46 / 84.99 | 11.34 | 13.57 |

The original method has lower adjusted medians in all three sections. A likely contributor to the apparent improvement with the original calibration is a shift in the effective range scale. Similar calibration errors can mask other motion errors. Use both views in follow-up work.

The [development record](development.json) binds both scale factors and all six camera outputs. Its SHA-256 is `98a5780007edff9285d774489b6817f919a0c8a7c72ee67d746e4bf2ace5477d`. Use the unadjusted geometry and all gates in the protocol for the decision. No test route contributed to these settings.
