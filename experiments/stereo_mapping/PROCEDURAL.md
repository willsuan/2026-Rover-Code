# Independent procedural camera fixture

This experiment produces shareable images, a local reconstruction and numerical depth checks without external data, pretrained coefficients or vehicle control. Its training and validation are separate from the [Devon Island comparison](PROTOCOL.md).

## What is known

The generator builds a 2.2 cm height grid, eroded escarpments and convex blocks. It scans each horizontal viewing direction from near to far, locating the first vertical terrain crossing. It interpolates inverse depth at the crossing and clips each ray against the rock half-spaces. Both eyes render independently. The cameras share angular sky radiance at infinity. Sun visibility, ambient shading and world-locked texture are approximations. The reference disparity is the renderer's selected surface at the pixel centre, with zero for the sky. It includes discretization of the terrain and ray sweep.

The camera pair has a 0.24 m baseline and a 388 px focal length. Grayscale images add mild independent lens-response differences, blur and read noise. The color stills omit these effects. A 14.4 m dolly has a known level pose and yaw at each of 84 instants, spaced by 0.2 s. The trajectory is prescribed. The terrain never predicts wheel loads, motion or traction.

## Partition before fitting

Use seed 2027 for appearance and reconstruction development. This demonstration features a hand-arranged group of foreground rocks. Never pool it with the held sites. All other seeds vary relief, outcrop placement, mineral textures, noise and dolly phase.

| Role | Seeds |
| --- | --- |
| Train | 1011, 1019, 1031, 1051 |
| Choose epochs | 1063, 1069 |
| Evaluate after freezing | 1087, 1103, 1117 |

Use the same image predictors and replay order as the real experiment. Train from scratch on 2,048 sampled supported rays per successful interval. Preserve failed transitions and reset memory. The fixed generator, optics and motion family are shared across all sites. These splits probe variation within one simulator. They establish no cross-device or synthetic-to-real transfer.

## Can a good-looking prediction still hide bad geometry?

The development scene showed that a reciprocal stereo match can create false depth on a low-texture sky. The simulator supplies a second supervision signal. For each ray projected from the recurrent depth memory, the geometric label is positive only if all three conditions hold.

* A finite scene surface exists in the simulated right camera.
* Absolute disparity error is at most 1 px.
* Relative axial depth error is at most 10%, calculated as `abs(reference_disparity / predicted_disparity - 1)`.

Fit a small auxiliary network on the same descriptors available to the temporal filter. One output scores this uncorrected label. A second proposes a bounded subpixel residual. Pick the epoch using the combined validation loss. Neither output changes the camera predictors, depth memory, pose or retrospective cloud. Reference poses and per-ray truth are scoring labels only.

Report the paired camera comparison separately on each site. For geometry, measure residual error on shared visible surface rays, include sky false positives in the label failure rate, compare rankings at exactly 70% of the same supported pixels and report coverage and observed failure above the fixed geometry score 0.95. Lower predicted brightness error, higher accumulated depth weight and stronger texture are ranking controls. The geometric score is not a safety probability. Accept the new ranking for this synthetic inspection task only if it yields fewer bad rays than all controls on each test site. Report residual regressions independently.
