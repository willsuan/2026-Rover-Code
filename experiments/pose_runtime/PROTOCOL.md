# Can the optical pose search produce identical measurements faster?

The [original optical estimator](../optical_release/) rotates a 301 × 301 grid at 90 coarse and 13 fine angles for each of two independent eyes and their combined image. Each rotation supplies an integral image for handle, stem and head rectangles across 3,249 candidate translations. The furthest rectangle corner determines which image prefix can affect any score.

## Preserve the estimator

Keep every camera validation, angle, translation, refinement, uncertainty calculation, abstention threshold and output field. Keep the same floating-point integral and rectangle sampling arithmetic, including the original upper left origin. Compare the original implementation with two alternatives.

* **Prefix** computes only the upper left output rectangle covering every accessed integral pixel and interpolation neighbor. Do not crop away leading rows or columns, since that can alter rounding.
* **Maps** additionally caches interpolation coordinates for the fixed coarse angles. Compare fixed-point remapping against the original affine operation before enabling a cached transform. Keep direct prefix rotations for fine angles if needed. A cache contains no scene pixels, selected headings, goals or outcomes.

Use earlier examples and procedural arrays for implementation tests. Reject any optimization with a changed measurement. In particular, a different pose that happens to preserve the accept flag fails this comparison. Check canonical camera observations, raster and edge fits, support, disagreement, uncertainty and combined optical and slide decisions. Validate that unexpected sensor input still fails. Separate one-time preparation and cache memory from per-review costs.

## Fresh comparison

Use 48 matched and 48 appearance-shifted target starts, and 24 non-target starts, from the earlier [camera planner](../release_mixture/PROTOCOL.md). First seeds are 1295100000, 1295101000 and 1295102000. Retain four starts per group beginning at 1295120000 with the same spacing for a software pilot. Use the checked scalar renderer and the same distribution of post-release motion. Keep independent physical starts, previous holds, stop reasons and missing windows in the ledger. The optimization changes no physical action.

On all available nominal windows, time the complete review from decoded depth and slides to the marker decision. Rotate execution order, warm the paths before measurement and keep one CPU thread. Record median and 95th percentile CPU and wall time. Compare mean paired savings using 4,000 whole-start resamples. Separately repeat the equivalence check on the first eight available windows in each target group under one shifted transform, both shifted and a missing second eye. A repeated condition adds no independent start.

The primary objective is lower warm CPU time on matched windows with exact agreement across every comparison. Keep changed paths experimental if they fail. This is a software result on one host and simulated imagery. It does not validate absolute calibration, safety, timing on the rover or the correctness of the original optical measurements.
