# How much does checking only visible corners change a geometry conclusion?

The [recorded transfer check](PROTOCOL.md) has to rely on distinctive reciprocal stereo patches. Those labels are sparse and imperfect. Repeat the **same past-only cloud and pose estimator** on a fresh procedural set with a known right-camera surface at every pixel. This allows a direct comparison of the full rendered geometry, the same truth on a small sample, and the sparse matcher on that sample. Neither the model nor any threshold may be changed in response.

Use original terrain seeds 4211, 4219, 4231, 4241 and 4253. For each 84-pair trajectory take 17-frame clips beginning at 0, 21, 42 and 63. The first sixteen measured pairs form a fresh cloud. The following left exposure can be tracked. Keep simulator poses, true surfaces and the new right image outside the forecasting interface. Complete all projections, probabilities and 70% and 0.95 gates before scoring. Retain failures, including clips with no usable map.

For each successful query compare the following measurements.

1. Score the entire projection against renderer truth.
2. On a uniform sample of the same size as the accepted patches, score against renderer truth. Use a deterministic draw specific to site, camera and screen.
3. On the actual patch locations, still score against renderer truth. This isolates spatial selection.
4. At those same locations, replace the true reference with the patch estimate. This isolates the label change.

Report both the main and strict screens. Use the original 70% masks, the fixed 0.95 masks, and the separate 70% ranking restricted to the sampled sites. Pool accepted and wrong counts for each measurement. For the original 70% masks check whether the patch proxy could plausibly stand in for full truth when comparing the frozen prior to view-specific scoring. Require the same direction of their difference in aggregate and on at least four of five sites, and a pooled wrong fraction for both scores within 0.25 percentage points or 20% of the true rate, whichever tolerance is larger. Require this on both screens. The test is diagnostic and a pass would apply only to these simulated conditions.
