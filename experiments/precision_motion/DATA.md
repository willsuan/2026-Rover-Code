# Data for the metric refinement

[Decision protocol](PROTOCOL.md) · [Earlier draws](../keyframe_motion/PROTOCOL.md)

Reuse the earlier 2,560 training drives and 1,408 development presentations. Preserve the exact images, calibration conventions, issued side requests and body rates. For the new refinements, regenerate the launch and even-numbered images only and check their hash against the control measurements. Check the physics, clock, reference coordinates and motion hash separately. Earlier targets never enter the refined measurements. The same rules apply to the 1,280 earlier calibration presentations.

Increase the training sample with four independent blocks. Use 256 ordinary motions and 256 compound motions in each. For each compound motion randomly perturb the rendered roll within ±15 mrad, pitch within ±45 mrad and height within ±60 mm on top of the existing errors. Each drive has one pose perturbation throughout. Add a second rendering of the 128 low-progress training motions in that block with the eight missing observations. The latter are explicitly paired with training motions. The camera history can change and the physical and inertial history must match. The fit therefore has 5,120 records representing 4,608 distinct motions.

For development and calibration add 384 ordinary and 384 randomly perturbed drives to each, plus the corresponding low-progress outage views. New ordinary and perturbed generation uses independent seeds 742201 through 742206 and 742221 through 742226, in order by training block, development and calibration. Use a separate seed offset of 100 for small plumbing tests. The sealed training and development sources must both be disjoint from calibration and the test motions.

All measurement readers use the same nominal rig. A plane estimated directly from images is a temporary hypothesis that expires. Any gross change still calls for an independent mechanical and calibration review.

## Additional diagnostic

Separate from the primary comparison, apply a moving bright region to both stereo images on a subset of nominal test drives after selection. Use the first 32 per rough stratum in each batch, and the first 64 ordinary drives per batch. Preserve bytes for the underlying nominal image checks. Keep all rows, including clipped or refused observations. Report before and after errors separately and document the exact perturbation. This stressor models saturation and a contrast veil. A real lens flare can have a different shape, sensor response and motion. No such stressor enters training or filter selection.
