# Reduce the cost of matching on camera return

On the first controlled single-worker measurement of 256 queries, the spectrum took 7.8 ms at the median on a busy Apple M4. The selected method including an additional plane fit took 48.6 ms and the version including a wider check took 58.7 ms. These are incremental durations after the nominal blind displacement has been computed.

## Implementation to evaluate

1. Move the 8,736-pixel tiled robust disparity fit to C++17. Keep the calibration, nine iterations, warp bounds, derivative conditions, tile reliability calculation and brightness checks. Let the existing OpenCV build compute the two gradient channels and brightness at both blur scales. Preserve the NumPy reference and expose an explicit choice of implementation.
2. Reuse the full correlation surface for the inner and extended searches. Keep the source and destination order, window, support and interpolation fixed. Preserve all existing refusal checks, forward and reverse agreement and the veto when a credible local hypothesis exists. Keep the candidate veto distinct from the original wide check.
3. Evaluate the option of preparing the first plane when the first missed exposure is detected. Count that work separately and in the total. Do not use any pixel from an exposure which has not arrived.

## Checks

Independently regenerate original predictions on the 1,024 ordinary queries, their seven 512-query variants and the development regression. Compare the original and optimized values of every projection status, confidence check and final estimate. Keep failed estimates in the input count. Record the largest horizontal change, any disagreement over 0.1 mm, and changes to errors above 80 mm. A disagreement in a status, absolute correction above 0.1 mm relative to the original, or change to an 80 mm error count rules out an equivalent implementation. Show timing and repeat regardless of the outcome. Continue to keep the portable reference in the review tool.

Use the same 256 queries as the [recovery timings](FOLLOWUP.md), after warmup. Interleave original and optimized paths, sample by paired query, disable OpenCV parallel regions and record the reported setting. Include the input validation, derivative computation, angular compensation, two eyes and decision but exclude sensor acquisition, motion prefix, disk and simulator. Keep every interruption. Compare unprepared to unprepared before looking at the option of cached work. Use a fresh output path for each independent timing and require stable numeric output.

## Results on the development machine

There were **zero** changes in the five horizontal estimates, projection and acceptance decisions, 80 mm crossings or learned weight on the 4,608 simulated queries and one development regression. Preparing the earlier frame separately gave identical decisions and values. This tests numerical equivalence on one build, including low contrast and outages. Other platforms still need this check. The C++ kernel also passed its focused memory and undefined behavior checks.

OpenCV 4.11 GCD reported one with parallel regions disabled. This is a loaded Apple M4 with other processes running. Times are **first / second pass** over the same 256 ordinary queries. See the [build and repeat commands](README.md).

| Preserve a credible local match | Median, ms | 95th, ms | Maximum, ms | At least 20 ms |
|---|---:|---:|---:|---:|
| Portable reference | 51.77 / 47.84 | 72.34 / 65.79 | 85.00 / 83.92 | 256 / 256 |
| Fused, both frames on return | 23.32 / 21.18 | 38.46 / 38.50 | 47.35 / 48.27 | 175 / 152 |
| Work moved earlier | 6.41 / 5.56 | 17.18 / 16.36 | 39.84 / 23.89 | 4 / 6 |
| Remaining on return | 15.86 / 15.31 | 28.94 / 28.67 | 43.21 / 40.48 | 77 / 57 |
| Sum of both stages per query | 23.23 / 21.22 | 39.72 / 35.78 | 57.84 / 51.39 | 171 / 150 |

Without preparation, fusion was faster for 247 / 244 of 256 pairs, with a median paired speed ratio of 2.21× / 2.18×. Preparation moves part of the cost into a camera outage. The time left on return still exceeded a 20 ms interval in many trials. The timing exercise evaluates the two stages consecutively. It does not demonstrate that spare compute was available during loss.

For comparison, the separate portable workload using the same queries measured 7.79 / 7.60 ms for the spectrum, 8.72 / 7.67 ms for the appearance gate, 47.68 / 44.82 ms for projected geometry, 48.59 / 43.63 ms for the selected model and 58.69 / 54.29 ms including the original two-way check. One geometric projection took 101 ms. Every run retained the slow queries. The original check and the local-preserving policy use different decision rules.

The audit SHA-256 on this build was `56bca6d83d0039437beb61d7570dc0542b5e673645dfc5e3a0f96e0e489650a5`. The two fused timing passes reproduced `30b9e2bc5f5fc1ae7722643ba6ee2a9393d18152d13eaffe13f55c9bb8d8501c` for their outputs. [Other camera costs](../../study_io/CAMERA.md).
