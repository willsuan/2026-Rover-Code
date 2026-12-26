# Can the camera review reuse its measured input?

The [projected release reader](../arm_direct/) spent most of its CPU time preparing camera evidence. Several paths reconstruct the same camera pair, rasterize the same occupancy features and run comparison models whose scores are never requested by the stationary selector. The execution order can change only if the measured result stays identical.

This is an implementation comparison. Make no changes to the fitted weights, motion checks, uncertainty, sensor budget, thresholds, marker, grip ranking or clearance rules. Keep the prior modules and their published hashes unchanged. Test four paths.

1. **Reference** executes the original camera-only observation and projected choice.
2. **Memo** reuses the last successfully measured hazard map within one call if the exact pixel arrays, exposure count, calibrated viewing geometry and measured handle basis all match.
3. **Color** also evaluates only the learned color head used by this selector. Keep the temporal raster validation and refuse any request for an unevaluated score.
4. **Single** also carries the admitted camera pair and hazard map into the final evidence, leverage, envelope and release checks. This avoids rebuilding both the five-frame and nine-frame observations on accepted paths. Discard all request data on return.

Measure time from the same decoded arrays through the projected choice, including refusals, rotating the order per input after warmup. Exclude model loading, file access, physics and scoring. Compare every grip record, release bank, observed pose hypothesis, byte of state, action and obstacle arrays, selected command and reported forecast for all four release modes. Any mismatch fails the run. Record deterministic digests separately from timing. Use independent starts for matched targets (48), shifted appearance (48), non-targets (24), and small-block scenes (48) with their paired color-interference controls. First seeds are 1292100000, 1292101000, 1292102000 and 1292103000 respectively. Use four cases each starting at 1292120000 with the same spacing for the pilot. Keep paired color conditions separate. Summarize median and 95th percentile CPU and wall time per path with 4,000 paired start resamples for mean timing differences.

The goal is reduced warm CPU time on matched targets with exact agreement on all reviewed records. Timing is specific to this host. Equality on this sample cannot establish universal equivalence or physical safety. Identical commands do not require new simulated outcomes to compare execution cost.
