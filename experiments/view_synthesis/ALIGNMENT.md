# Does the learned view model improve motion estimates?

[Direct Sparse Odometry](https://arxiv.org/abs/1607.02565) motivates photometric alignment with explicit brightness terms. Here the task is smaller. Given a valid two-exposure stereo estimate, try a bounded local pose refinement using the next image. We do not implement keyframe bundle adjustment or relocalization. On failure retain the source estimate. If the stereo estimate has a gap, preserve the gap.

## Fixed choices

* Use the [recordings and models](PROTOCOL.md) unchanged. The source pose is the descriptor-based stereo estimator. Because this source used the same images and supplied the training targets, it is neither independent nor ground truth. Make all pose estimates before opening the position reference. Section 22 informed this method. Evaluate once on 08 after fixing the algorithm and summary measures.
* Sample every fifth source pixel in both axes. Require the common projection support, a 6 px margin, local contrast over 5, peak correlation over 0.6 and neighbouring stereo support over 75%. At least 120 points with spatial support in five of twelve image bins must remain. Do not realign after changing correspondences.
* Compare the unmodified stereo estimate, affine brightness correction with fixed depth and scale, and three photometric alternatives. The latter are robust linear regression, neural appearance and the full neural model including the subpixel correction. Use the same optimizer for all four direct estimates. Freeze predicted brightness, scale and range for the initial pose before iterating. The inverse depth offset serves only the photometric objective.
* [Optimize](align.py) a robust log loss with a six-degree-of-freedom left perturbation plus two affine brightness parameters. Use analytical derivatives of the actual bilinear interpolant, finite regularization, bounded updates (35 mm and 25 mrad in the relative camera frame), a three-step line search and at most six iterations. Stop on non-descent, invalid geometry or small motion. Require spatially distributed agreement, texture in the second image and intensity correlation. A brightness decrease without geometric evidence can otherwise look like improvement.
* All timing placeholders in the archived odometry rows are zero. No latency is measured in this comparison. No correction is sent to a pose filter or robot.

## Outcomes

For the registered **10 m chord** comparison use the 95th percentile absolute difference in 3D endpoint distances between the survey and odometry, measured on the same connected intervals for all methods. Include 1, 5 and 25 m windows. These overlapping windows are correlated. An endpoint distance is insensitive to heading and global alignment. Every new uninterrupted chain starts at a fresh origin. A lost segment cannot be recovered by this method.

For an unbroken trajectory also report 3D and horizontal endpoint errors, using the published starting rotation and initial position with no scale or trajectory fit. Include the secondary fixed-gain tilt comparison from the [previous study](../stereo_odometry/README.md) when continuous. It uses only the recorded inclinometer updates after initialization. No fitted alignment, sun-based heading updates or satellite corrections are allowed. Compare against both the original estimate and fixed-geometry direct refinement. A lower photometric residual alone cannot select a method.

```sh
for split in dev test
do
  python -m view_synthesis.track "$DATA" "$R/conditions" "$R/points" "$R/models" "$R/track-$split" "$split"
  python -m view_synthesis.track "$DATA" "$R/conditions" "$R/points" "$R/models" "$R/track-$split" "$split" --verify
done
```
