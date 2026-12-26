# When both cameras agree and the table is in the wrong place

The earlier [grasp](../active_grasp/) and [release](../arm_futures/) studies assume surveyed transforms from a local table to two rectified cameras. Suppose both transforms use the same incorrect origin and heading. A point on the table stays on the table and observations in the two views can still agree. Can an independent check detect this failure, preserve clean grasps and recover placements in simulation?

This is an offline test of a hypothetical bench fixture. It requires one extra grayscale image from each camera before the grasp recording. These auxiliary captures show eight known marks on a registration plate and two marks on independent supports. The cameras, table and arm base are assumed locked throughout. The tool and plate are observed separately. No physical mount, tagged field environment or additional sensor stream is assumed available on the rover. No diagnostic output will update live calibration or authorize movement.

## Freeze the observation rule

Use a 640 × 640 rectified image with the same optical center and crop as each 160 × 160 grip image, four times the focal length in pixels and principal point (319.5, 319.5). The two highest IDs in a fixture of ten 36 mm square ArUco markers are independent witnesses. Register their surveyed centers separately. Hold them out of every estimate of the registration transform.

1. Detect the marker corners in each grayscale image and refine them. Use only markers decoded uniquely with plausible size on the reported table plane. Reject unknown or duplicate IDs. Backproject the four corners to that plane and average them. No depth readings, object positions or episode IDs enter this fit.
2. Estimate a planar rigid map from the reported points to the survey. Try all two-ID hypotheses on the average of the two views. Count an ID as support only when both individual residuals are at most 1.6 mm. Resolve ties by mean squared inlier residual and then marker order. Refit on that support. Require at least five inliers and at least 65 mm root mean square spread on the weak axis.
3. Check the refit, maximum change omitting any one ID, disagreement of independent per-camera fits and magnitude of the proposed correction. Measure differences by worst displacement on a 250 mm radius disk. Hold for instability above 0.8 mm, camera disagreement above 1.2 mm, translation beyond 16 mm or rotation beyond 2.5°. Require both independent witness IDs in both views, each within 1.5 mm of its survey position after applying the estimated transform.
4. Report consistency and keep the original transforms when the maximum estimated displacement is at most 0.75 mm. Otherwise request a registration review. Only the synthetic experiment may also evaluate the proposed correction in memory. Every grip must pass the full original camera and geometry screens using the resulting calibration.

## Quantify uncertainty

Use 192 new synthetic auxiliary pairs for calibration. Apply a random common planar translation of length 6–14 mm and a rotation between −2° and +2° to the reported transforms. The rendered cameras stay fixed. Add defocus, lighting variation, pixel noise and mark placement perturbations. One quarter of fixtures have one misplaced registration marker. Use only fits passing the independent checks. Record the worst remaining displacement over the disk against the injected mapping and retain a constant radius at the one-indexed order statistic `ceil(.95 × (n + 1))`. Also calibrate a variable radius at that rank by first dividing the displacement by

```
0.16 mm + sqrt(rms² / support + (camera_gap / 2)²
               + leave_one_out² + (max_witness / 2)²).
```

The radii describe planar registration conditional on the generator and accepted evidence. No radius transfers to physical recordings. The two held checks below use fresh starts. Report both coverage and refusals. Compare a stricter synthetic rule withholding the proposed correction and the entire grasp if the variable radius exceeds 1 mm.

## New camera checks

Use 96 new paired fixtures. Compare nominal and changed registration, hiding one independent marker, a discrepancy confined to one camera, three outlier IDs, a 0.75° tilt error outside the fitted model, reduced lighting and resolution, a moved plate with stationary witnesses, and moving the witnesses along with the plate. The last condition deliberately breaks the independence assumption. Report disagreements, holds, erroneous corrections and residuals with all conditions separate. On tilted cameras report the largest observed localization error on a sampled 3D grid instead of an exact planar bound.

## New physical checks

Use 144 new simulated target starts with multiple obstacle sizes and all six appearance settings, plus 72 non-targets. Use identical image bytes, physics and targets across methods within a start. The primary comparison is corrected against uncorrected common drift on verified transfers. Also report 5 mm and 10 mm placements, held attempts, mechanical refusals, unintended contacts, grip losses, incorrect proposals on non-targets and paired changes in incidents. Count every scene. Give paired 95% intervals using 4,000 whole-start resamples.

- Compare nominal operation with and without checking registration. Include a control that withholds any request for calibration review under common drift.
- Under common drift compare the original reader, the independently checked correction and the stricter variable-radius rule. Include a one-camera ablation using only that eye's decoded marks with the same witness requirement. Both cameras still feed the grasp reader.
- With a shifted registration plate and correct camera metadata compare a plate-only fit with the independent check. Withholding either proposal ends the attempt. No later successful branch may replace it.

Time the auxiliary measurement on one CPU thread. Report the additional exposures separately from the grasp observations. Keep individual images, fit evidence and measured simulated outcomes for a recovery, a negative result and a withheld proposal where available. Select examples after scoring. Preserve all pre-contact task denominators.

The short pilot uses 24 calibration, 8 camera and 12 physical starts per partition, with disjoint seeds, to check the software. Its results do not contribute to held counts. The physical comparisons retain the [original](../active_grasp/RESULTS.md) controller, object model, independent verification and observational limitations.

## Separate tilt check

A single synthetic pilot image pair suggested that a tilted mount can still pass the planar fit. Before scoring the main experiments, add an independent check using the original axial ranges. Keep all original comparisons. Report the extra test separately on the same physical starts under nominal settings, the common translation and rotation, and the 0.75° tilt. Also include direct range-only perturbations of +6 mm in both cameras or complete loss of one eye for this check, with no additional arm execution.

Use only the first five frames from each camera. Fit the plane robustly to an outer annulus of observed table support, keeping the views separate. Require 12 azimuth sectors with at least 30 observations per sector in each eye, 800 valid pixels or more in total per eye, no more than 4 mm center displacement and no more than 2 mm predicted height change at the 250 mm rim relative to the center. Hold if either eye fails any condition. These are fixed synthetic tolerances. The check can veto but cannot alter a proposed correction. The measured plane still cannot resolve a shared in-plane shift. The extra test measures availability and physical outcomes, including cases where a false veto costs a successful transfer.
