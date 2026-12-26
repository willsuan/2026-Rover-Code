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

## Observed results

The independent fit used **679,936 training rays and 339,968 selection rays**. All neural models selected epoch 18. The saved numerical bundle has SHA-256 `fbfe59e8e1500cddeb22ffd5fc11f541411950d85bb28f61350744daf874b696` on the original CPU environment. Rerun with the [procedural commands](README.md). The 2027 illustration played no part in these tables.

All 249 held transitions tracked. Every missing right view was predicted before the renderer's answer entered scoring or the next map update. Whole-frame absolute errors include unsupported pixels carried from the previous right exposure. Values are mean gray levels on a 0–255 scale.

| Predictor | 1087 | 1103 | 1117 |
| --- | ---: | ---: | ---: |
| Carry right | 13.764 | 12.921 | 12.002 |
| Copy current left | 18.724 | 17.371 | 16.333 |
| Current left with one-pair depth | 4.436 | 4.472 | 4.094 |
| Current left with recurrent depth | 4.442 | 4.482 | 4.150 |
| Previous right warped with recurrent depth | 4.110 | 4.051 | 3.790 |
| Robust linear regression | 2.848 | 2.815 | 2.600 |
| Learned local patch | 2.809 | 2.773 | 2.554 |
| Temporal filter with one-pair depth | 2.737 | 2.708 | 2.511 |
| **Temporal filter with recurrent depth** | **2.637** | **2.613** | **2.422** |

Recurrent depth increased mean projected coverage from 89.44%, 89.35% and 87.63% to 93.52%, 93.03% and 93.20%. With bilinear appearance alone that change **increased** whole-frame error on each site. With the temporal filter it lowered error even on common support, from 2.105, 2.049 and 1.976 to 2.018, 1.963 and 1.898. Accumulated camera translation ended 3.16, 2.54 and 1.22 cm from the prescribed pose after the dolly. This easy level trajectory has no pitch, roll or vibration.

### Reliability of the projected geometry

Sky pixels account for most geometric failures. The model can exploit the fixed horizon and camera height. Compare percentages of bad rays after retaining 70% of each frame's supported rays. Lower is better.

| Ranking | 1087 | 1103 | 1117 |
| --- | ---: | ---: | ---: |
| No filtering, all supported | 18.128% | 18.873% | 24.912% |
| High fusion weight | 3.605% | 3.892% | 3.082% |
| Low predicted brightness error | 24.088% | 25.095% | 33.632% |
| High local texture | 3.230% | 3.206% | 4.155% |
| **Learned geometry score** | **0.183%** | **0.147%** | **0.367%** |

The learned score met the three-site ranking criterion. At the separate fixed score threshold 0.95, it retained 73.68%, 72.35% and 67.38% of the **whole canvas**. Observed failure rates within those selections were 0.418%, 0.362% and 0.477%. These are averages of per-frame rates. Ranking a ray by a small predicted brightness error was particularly harmful for geometry. A smooth sky is easy to paint.

The correction is evaluated independently of thresholding. Require both depth forecasts to cover a renderer surface. That mask covered 77.39%, 76.19% and 70.77% of the canvas.

| Disparity check on shared finite surfaces | 1087 | 1103 | 1117 |
| --- | ---: | ---: | ---: |
| One-pair mean error (px) | 0.1635 | 0.1613 | 0.1587 |
| Recurrent mean error (px) | 0.1346 | 0.1319 | 0.1284 |
| Corrected mean error (px) | **0.1061** | **0.1036** | **0.1048** |
| One-pair error above 1 px | 0.682% | 0.662% | 0.737% |
| Recurrent error above 1 px | 0.698% | 0.644% | 0.727% |
| Corrected error above 1 px | 0.645% | 0.588% | 0.673% |
| One-pair axial error above 10% | 1.113% | 1.208% | 1.239% |
| Recurrent axial error above 10% | 0.958% | 0.885% | 1.092% |
| Corrected axial error above 10% | 0.905% | 0.830% | 1.026% |

On 1087 the uncorrected recurrent map had more outliers above one pixel than one-pair depth. Even after correction, some finite distances are wrong. [The recorded check](RESULTS.md) also found increased same-matcher disagreement, without independent per-ray truth. Keep the synthetic classifier and subpixel residual out of operational navigation.
