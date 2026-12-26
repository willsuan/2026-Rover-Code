# Can stereo scores eliminate redundant rotations?

Use the same [receiving-camera detector](../optical_release/README.md) and [exact-prefix baseline](../pose_runtime/README.md). After each independent eye has been measured, the fused occupancy signal equals their arithmetic mean. Rotation, rectangle integration and weighted scoring are linear in exact arithmetic. On this float32 implementation the mean of the two score maps need not equal the score of the mean image.

Use the mean scores only to choose which angles to **evaluate again exactly**. First evaluate the leading estimated angle. Use two translations of this fully evaluated angle farther than 16 mm apart to get a lower bound on the best distant alternative, whatever the final refined location. At least one translation must be at least 8 mm away. Retain every other angle whose estimated maximum plus 0.05 score units can reach the lower bound. Preserve tie order, subpixel fit, edge refinement, ambiguity margin and all refusal paths. Use exhaustive evaluation when either eye lacks a search or the required arithmetic assumptions fail an input check.

## Comparison

Develop with procedural inputs and the 44-start static software pilot. Freeze before replaying the [original stationary-depth study](../static_witness/README.md) with 192 matched, 128 appearance-shifted and 72 non-target requests. These are previously measured starts. This comparison measures numerical behavior and execution cost only.

* Retain every original request, including holds and missing windows. Regenerate all available nominal post-release depths with the original scalar renderer. Check the archived camera record and optical response before crediting agreement.
* Compare the original full search, both exhaustive prefix implementations and their corresponding restricted fused searches, including cached and uncached interpolation. Compare complete measurement bytes and downstream decisions. Any mismatch fails.
* For each restricted search independently reconstruct the full fused scores. Bound the observed score residual at every translation of every angle. Check the lower bound, all kept scores and every excluded maximum against the reference. Also quantify what happens if the raw mean score replaces the original coarse computation directly.
* On the first eight available windows per target group repeat the same numerical comparisons after an 8 mm error in one eye, an 8 mm error in both eyes and loss of the second eye. Keep these controls separate from nominal results. Their physical starts are shared.
* Use one CPU thread. Warm every path, rotate measurement order and compare complete decoded-camera reviews, including decisions and refusals. Record CPU and wall median and 95th percentile, individual regressions and mean paired savings with 4,000 resamples of whole nominal starts. Record setup and storage separately. Diagnostic rescoring and simulator work are outside the timed paths.

The primary comparison is lower mean warm CPU time on matched windows against the earlier cached implementation, conditional on exact agreement in all cases. A conservative numerical allowance on this build is not a guarantee for arbitrary numerical kernels. This experiment does not change registration evidence or correct calibration errors.
