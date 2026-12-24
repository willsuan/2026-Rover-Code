# Can a stereo pair warn us that the ground prior is wrong?

[Motion model](README.md) · [Primary drive design](PROTOCOL.md)

## What can and cannot be checked

At rest on a surveyed and textured **horizontal** surface, a specified rectified rig predicts an affine disparity over the floor. In left pixel coordinates, with camera up direction `n` in the optical basis, distance to that plane `h`, focal length `f`, baseline `b` and calibrated ray `r = [(u−cx)/f, (v−cy)/f, 1]`, the prediction is `d = −fb (r·n) / h`. This fixture has zero disparity offset. Gravity is supplied from a separate stationary inertial sample.

Measure the discrepancy in pixels. Do not infer that a particular bolt moved. A pitched floor, loading, tire compression, flex, gyro misalignment, a shifted baseline and a changed camera height can have similar effects. On a uniform plane, horizontal translation and yaw around gravity need not change the disparity at all. A pitch and height change can also partially compensate. A match here cannot replace a surveyed target, stereo calibration or motion test. A missing, unknown, inconsistent or unobservable input cannot create a new calibration.

## Comparison fixed before the score

All three approaches use the same rectified 192 × 120 grayscale images. Compare the nominal plane and fitted plane over the rectangle with columns 18–173 and rows 22–77. Mask neither obstacles nor stripes from ground truth.

* Fit a robust affine disparity to the earlier semi-global stereo output. No vertical correction is available to this comparator.
* Optimize an affine disparity, vertical shift, gain and offset from the symmetric brightness residual. Warp both images to a shared middle coordinate. Use four iterations after 1.4 px smoothing, then five after 0.7 px, with robust intensity weights.
* Repeat that fit with one extra step. Pool a linearized horizontal disparity adjustment in each 12 × 8 tile. Reduce the influence of adjustments far from their median using estimated local gradient support. A curb can disturb a whole tile even if each pixel has a plausible individual correspondence.

Score the root mean square difference between inferred and expected horizontal disparity, combined in quadrature with any measured vertical shift. Reject low support and weak texture explicitly. Use separate 97.5% finite-sample empirical cutoffs for the three scores on informative calibration observations. Count abstentions both as unavailable and separately from actual warnings. Report the statistical tradeoff even for a method that rarely supplies a reading.

The initial solver, crop and reject criteria were developed with the motion pilot seed 734020. Those scenes are excluded. Use seed 450071, 256 independent calibration scenes and 256 independent test scenes. For each scene, draw the combined stationary fixture, then record the same view on irregular and striped textures. Use the higher score of the pair for calibration, only where **both** are observable. This is a conservative pair-level reference under the specified synthetic mix. No claim of coverage under distribution shift.

Compare on withheld ordinary surfaces, 50 mm raised mounts, 45 mrad pitch, 45 mrad roll, a combined 50 mm lift and 30 mrad pitch, 0.75 px vertical disparity, 80 mrad yaw, a 50 mm horizontal offset, blur with weak contrast and a blank substrate. Share mechanical draw, initial attitude, scene, albedo seed and camera noise across interventions. Do not count texture or mounting repeats as new vehicles. Primary measure is the number of **explicit warnings** per scene averaged over raised and pitched mounts and both textures, paired with each alternative. Also measure warnings on unchanged mounts. Resample paired scenes 4,000 times. Show per-condition rates and disagreement against projected true plane as a diagnostic. Keep false warnings, missed shifts and unknowns visible. A useful discrepancy test can still be blind to the yaw, translation or combined faults.

Use only observations available at departure. No action, motion default, profile update, automatic correction or input to the original ground-motion comparison follows from this experiment.
