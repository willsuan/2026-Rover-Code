# Can a retrospective surface reconstruction tell where it is wrong?

A visible point cloud may give a convincing view even when the nearest surface is wrong or no original camera could see the area. This study predicts where a **completed** stereo reconstruction deserves a hole. The previous [missing-camera test](../PROCEDURAL.md) was causal. The surface test uses all original measurements before rendering and evaluates a separate virtual camera. No outside recordings or fitted camera models enter this experiment.

## Freeze the sites and viewpoints

Use the first 48 instants of each [84-frame procedural dolly](../PROCEDURAL.md). The terrain, rock placements, texture, sensor noise and phase vary by site. The generator, optics, horizon and trajectory family are shared. Use a new set of seeds.

| Role | Seeds |
| --- | --- |
| Fit surface reliability | 307, 311, 313, 317 |
| Choose model and epoch | 331, 337 |
| Score without refitting | 347, 349, 353, 359, 367 |
| Optional illustrations, full 84 frames | 2027 |

Build the display cloud with the original stereo matcher, left-image motion, recurrent depth, staggered sample grid and 4 cm voxel merger. A tracking refusal breaks the continuous reconstruction. Do not fill it from the simulator. Keep both reference disparities and camera poses outside cloud construction and confidence inference.

At source indices 3, 11, 19, 27, 35 and 43 place a new camera alternately 0.92 m left and 1.12 m right of the original left camera, raised by 0.14 m. Yaw back toward a point 7 m ahead. These are novel viewpoints of the same static terrain. Use the requested pose relative to the true initial frame to render the map, with no trajectory alignment to later measurements. Independently raycast the same viewpoint in the simulator for the answer.

## What the predictor sees

For each oriented disk, collect evidence in **estimated** camera coordinates across the original measured left images and disparities. Include reprojection agreement, evidence that an intervening surface hid the disk, contradictions from measurements behind it, observation span, parallax, appearance agreement and view angle. This is a retrospective assessment and includes views that contributed to the disk.

Compare the original cloud confidence, a geometric vote favoring support and penalizing free-space contradictions, logistic regression and a small nonlinear classifier on the same evidence. Both learned methods see only original measurements and cloud attributes. Fit from scratch with at most 16,384 supported ray samples per novel training view. Assign each sample the winning disk's evidence and a binary target. Choose the lower validation Brier score between the two learned methods. Do not choose on test results.

Intersect pixel-centre rays with finite oriented disks. Always score the nearest front-facing hit. Rejecting a disk leaves a hole and never reveals another candidate behind it. Count a hit as wrong for sky support, absolute disparity error above 1 px, or relative axial depth error above 10%. Absolute errors use the actual predicted intersection with the disk, so a poorly oriented footprint can fail at its edges.

## What matters

Compare equal numbers of accepted rays within each novel view. Keep 70% of the rendered hits ranked by each method. Include the original confidence threshold 0.30 separately. Report the learned score threshold 0.95 separately, with its coverage and observed failure rate. The original heuristic is a display score and has no probabilistic interpretation.

A finite target ray is **unseen** when neither eye at any original instant samples that surface under the following geometric check. Project its reference 3D point into each original camera using the original reference poses. On an in-bounds projection, count it as seen if any of the four neighboring pixel centres has finite renderer disparity within 1 pixel and 10% relative depth. This defines a visibility proxy affected by discretization and the depth tolerances. It cannot certify that a particular stereo measurement was correct.

Weight the five test sites equally. Pool counts across the six poses within each site. At 70% retention measure both bad hits per accepted hit and bad accepted hits per unseen finite pixel. Also report the fraction of unseen finite pixels accepted at all. Recommend the learned score for this display only if it lowers both site-mean rates against the raw and geometric controls and lowers the general error rate against both on at least four sites. Keep failures visible. There is no navigation, collision-avoidance or field certification claim.
