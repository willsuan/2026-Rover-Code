# What if an image changes before the grasp decision?

The isolated [pad check](CONFIRMATION.md) lost its apparent advantage under camera-fixed color contamination. That test held the original action constant. This follow-up changes the camera record **before any perception step**. It reruns the full [measured-tail placement reader](PRECISION.md) and simulates all resulting transfer choices.

Use the existing calibration files with no further training or threshold fitting. Each new scene is observed under four conditions. Keep their results separate.

| Condition | Color channels | Optical depth |
| --- | --- | --- |
| Nominal | Original | Original |
| Pattern | Independent smooth interference in each camera, fixed over all nine exposures | Original |
| Yaw | Original | Last four exposures of both views rendered from a shifted angle |
| Both | Same interference as pattern | Same late shift as yaw |

The interference uses the existing [camera pattern](../near_surface/archive.py), a random 56 × 56 field per color channel with standard deviation 23 intensity units, enlarged by cubic interpolation and clipped after addition. The depth fault uses [the same renderer intervention](sensors.py) as the earlier isolated measurement. Shift azimuth by 0.25° in magnitude with original noise draws, unchanged color and unchanged calibration metadata. Use a positive shift on even indices and negative on odd indices. Reverse this assignment in the second 72 cases. The initial five depth measurements are identical. A later shift cannot change a five-exposure decision. Reject a comparison if that invariant fails.

## Controls

- **Placed** runs the calibrated identity, contact, approach, motion, appearance, leverage and release pipeline on each condition.
- **Independent depth check** can only refuse an existing proposal. On each camera separately run the existing [pad corridor check](../grip_depth/clearance.py) using measured points. Require a supported tail from unsmoothed per-ray averages in both eyes and the same −24 mm worst-case lever limit using the direct-range calibration. For nine-frame decisions also require agreement on both cameras between the disjoint windows under the fixed local average with its original limit. The extra veto receives a proposed grip derived from the full reader. Its own tests use depth and calibration only.
- **No RGB** gives the same reader a constant neutral value of 127 instead of measured color, retaining the original or altered depth observations. This tests sensitivity of the trained system to missing color. Its weights were not retrained for depth alone. A given depth input has the same neutral result in both color conditions.
- **No image** withholds both channels. The diagnostic refuses the record before parsing frames and cannot reuse a previous pose. This control checks behavior during an outage.

Every proposal is frozen before the simulator or the target label is consulted. Simulate distinct commanded transfers using the same scene and physical parameters. Repeated choices within a scene can reuse the same physical result. The evaluator requires the actual visible contact point, completed transfer, previous witness and no unintended contact. The two accuracy thresholds use the measured in-plane error. Contacts, grip losses, incorrect proposals, refusals and all unsuccessful transfers count against the corresponding group. A non-target never undergoes physical transfer.

## Independent cases

| Group | Starts | First seed | Layout |
| --- | ---: | ---: | --- |
| Small | 144 | 1284100000 | High depth loss and small blocks |
| Mixed | 144 | 1284101000 | Six appearances across small, low, thin and solid layouts |
| Non-target | 72 | 1284102000 | Twelve other tools under six appearances |

Use the [existing scene layout schedule](archive.py) with fresh seeds. The separate 12-case pilots start at 1284120000 with the same spacing. The cases contribute no evidence to earlier studies. The main quantities of interest are changes from nominal in verified transfers, 5 and 10 mm successes, contacts and lost grips for the full reader. Report the same measures for the independent veto and neutral control. Use 4,000 whole-scene paired resamples per contrast, accounting for all holds. These comparisons characterize specific synthetic faults. Remaining unchanged or failing conservatively in one generator cannot demonstrate robustness on a different camera.

## Clean synthetic surfaces

A lower mean range error can obscure a thin obstacle. Use a separate [renderer assay](surfaces.py) on 144 further high-dropout small-block scenes beginning at 1285100000. The six-case pilot begins at 1285120000. Hold the fitted range kernels fixed and compare the same nine exposures under original color, the interference field and constant RGB. Estimate every range map before consulting the synthetic scene geometry.

Record the renderer's pre-noise axial depth and verify that the first noisy frame still matches the original exposure exactly. Render a second time without the barrier. Only changed rays at the known block-top height count as top pixels. For the nearby empty surface, take a four-pixel halo around the entire visible barrier silhouette and retain only unchanged table returns. Compare on rays supported by both the temporal reader and the common measured-ray filter. Report all visible pixel counts, common support and scenes with at least one comparable pixel. Compute mean squared height error and signed bias in millimetres per scene and average the scenes equally. Also report the fraction at or above 4 mm on the top and nearby table. This is a diagnostic threshold, separate from any grip decision. The targets describe what this renderer drew and make no claim about real depth precision.
