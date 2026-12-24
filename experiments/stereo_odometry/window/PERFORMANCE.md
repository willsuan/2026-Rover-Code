# Reduce the cost of the current stereo estimator

[Choice and thresholds](DECISION.md) · [Passive recording reader](../../../tools/rover_lab/window_review.md)

On a short profile from development section 22, extracting the same RootSIFT features took about 57% of adjacent-pair processing, nearest-neighbor matching 18% and stereo correlation 19%. Separately, the Schur reduction and linearization dominated the rolling adjustment. This profile used instrumentation and a busy laptop. Obtain fresh paired times for any speed claim.

## Preserve the full correspondence decision

1. Keep extraction, feature budget, ratio test, one-to-one order, pixel locations and the disparity checks unchanged. First form a loose neighborhood by matrix multiplication for 128-dimensional unit vectors. Retain every candidate close to the approximate second-best dot product. Recompute the original float distances and tie resolution with OpenCV on that mask. Fall back to a complete search on unusual inputs. Keep the complete search available as a comparison.
2. Cache the disparity evaluated at a given feature in the prior image. Include invalid measurements in the cache. The key must refer to exactly one extraction of one immutable image. Never transfer a cache across a camera reset, reordered sequence or lost observation.
3. Compare the entire ordered track matrix against independent captures, including missing entries, on all five sections. Test exact ties, near ties, absent features, zero rows, close-to-threshold passes, cache invalidation and fallback. Require the **same numerical tracks** at every interval and separately compare the float distances and identities of the first two neighbors. A single unexplained discrepancy rules out a drop-in substitution on that build. Backend math still requires checking on each target.
4. Time extraction, complete and masked neighbors, full and cached disparity and whole adjacent transitions in a counterbalanced order. Identify setup, excluded image decoding, evidence checks, machine, versions, parallelism, sample count and whether jobs ran concurrently. Include slow cases. Keep setup and timing out of numerical identities.

## Reduce a full window without a dense cross term

Keep the same observation eligibility, measurements, camera updates, bounds and convergence checks. Form the three-coordinate landmark equations together in C++17. Solve one triangular system per point after adding the same small diagonal term. Accumulate pose blocks only for cameras that see that point. Keep the existing NumPy condition check and dense camera solve. Apply the triangular factors in reverse to recover the point steps. This should avoid most temporary arrays in the inner loop.

Test against the full joint least-squares step, the existing numerical fit and complete replays. Fail a substitute if any acceptance, fallback, reported landmark count or iteration changes, if any maximum entry of an emitted increment differs by more than 1e-6, or if any connected origin-to-current pose entry changes by more than 1e-5. Reproduce outcomes twice on every route. Keep timings and numerical decisions separate. Retain the portable reference and optional acceleration as distinct paths.

## Pair complete streaming measurements

Use each of the five recordings. Pick four 16-interval clips at fixed offsets by splitting the index range into four equally spaced starts from the first to the last possible clip. Keep every pause or refusal at those offsets. Warm each of the four paths with the same five frames and rotate their order within each section. Repeat with identical numerical evidence. These short independent starts include the empty-window cost, so the steady-state result is not a hard deadline.

Compare the portable observer, masked matches and cached disparities alone, sparse elimination alone and both changes together. Time the call from decoded, immutable stereo bytes in memory through the full camera increment or refusal. Include input copies, features, stereo, geometric checks, accumulation and the first use of each window. Report first-frame preparation separately and include its work in totals. Exclude reading the archive, verification and telemetry serialization. Check each timed track, refusal and resulting pose against the reference on the same frames, with the same bounds as the numerical replay. Show complete timing distributions, including scheduling delays. Separate the timings measured on a busy host from quieter repeats.
