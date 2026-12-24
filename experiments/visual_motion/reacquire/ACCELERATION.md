# Reduce the cost of matching on camera return

On the first controlled single-worker measurement of 256 queries, the spectrum took 7.8 ms at the median on a busy Apple M4. The selected method including an additional plane fit took 48.6 ms and the version including a wider check took 58.7 ms. These are incremental durations after the nominal blind displacement has been computed.

## Implementation to evaluate

1. Move the 8,736-pixel tiled robust disparity fit to C++17. Keep the calibration, nine iterations, warp bounds, derivative conditions, tile reliability calculation and brightness checks. Let the existing OpenCV build compute the two gradient channels and brightness at both blur scales. Preserve the NumPy reference and expose an explicit choice of implementation.
2. Reuse the full correlation surface for the inner and extended searches. Keep the source and destination order, window, support and interpolation fixed. Preserve all existing refusal checks, forward and reverse agreement and the veto when a credible local hypothesis exists. Keep the candidate veto distinct from the original wide check.
3. Evaluate the option of preparing the first plane when the first missed exposure is detected. Count that work separately and in the total. Do not use any pixel from an exposure which has not arrived.

## Checks

Independently regenerate original predictions on the 1,024 ordinary queries, their seven 512-query variants and the development regression. Compare the original and optimized values of every projection status, confidence check and final estimate. Keep failed estimates in the input count. Record the largest horizontal change, any disagreement over 0.1 mm, and changes to errors above 80 mm. A disagreement in a status, absolute correction above 0.1 mm relative to the original, or change to an 80 mm error count rules out an equivalent implementation. Show timing and repeat regardless of the outcome. Continue to keep the portable reference in the review tool.

Use the same 256 queries as the [recovery timings](FOLLOWUP.md), after warmup. Interleave original and optimized paths, sample by paired query, disable OpenCV parallel regions and record the reported setting. Include the input validation, derivative computation, angular compensation, two eyes and decision but exclude sensor acquisition, motion prefix, disk and simulator. Keep every interruption. Compare unprepared to unprepared before looking at the option of cached work. Use a fresh output path for each independent timing and require stable numeric output.
