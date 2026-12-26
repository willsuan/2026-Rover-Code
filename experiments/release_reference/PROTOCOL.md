# Can an independent view of the arm disprove a misleading table reference?

In the [original receiving study](../optical_release/RESULTS.md) an 8 mm change to both camera transforms left the measured disagreement small. In the [table survey](../table_witness/RESULTS.md), two stationary marks could expose a moved plate. They could also move with the plate. This study combines both problems in the same post-release observation. A supplementary diagnostic compares the **raised gripper** in those same depth frames with independent joint measurements. Test whether that check exposes a common error that the plate and both witnesses accept.

## Independent physical starts

Use 192 matched, 96 appearance-shifted and 72 non-target requests from the same scene schedule with first seeds 1294100000, 1294101000 and 1294102000. For software checks only, use 12 per group starting at 1294120000 with the same spacing. Keep this study separate from the [blinded mixture](../release_mixture/PROTOCOL.md). Keep its marker distribution, projected fixed-heading camera planner, gripper witness, physical controls, hidden impulse distribution, stopping rule and late five depth exposures per eye. Execute each distinct physical start once. No intervention or resumed motion after a stopped transfer.

Generate two simultaneous 640 × 640 auxiliary grayscale exposures at the last depth timestamp. Paint the surveyed squares on the table and ray cast the simulated arm, gripper, tool and obstacles against the rays from each actual lens. Nearer solids can hide or truncate markers. Apply point spread, illumination and noise. Use the original [plate and two separate witnesses](../table_witness/), including print scatter and occasional misprints. Assume synchronized optics and an independent survey into the arm base frame. These are synthetic measurements. No physical mount or sensor availability is assumed.

Generate one synchronized five-axis sample from the independent simulated encoder readout at the same instant. Remove the simulator's internal angle offsets in the sensor model, then add independent 0.0007 rad standard-deviation Gaussian noise to each joint. The observer must use a separate fit of the existing arm survey with 100 fitting and 40 checking rows, never the exact simulator arm or tool pose. Assume known rigid camera-to-base and gripper geometry except for the declared changes. This optional path requires referenced, synchronized joints.

## Changes to the observation, keeping the outcome fixed

| Condition | Injected disagreement |
| --- | --- |
| Nominal | No change |
| Both | Original 8 mm common translation of both reported camera frames |
| Common | Original table study's 6–14 mm translation and up to 2° in-plane rotation |
| One | Original 8 mm change to one reported frame |
| Tilt | Original table study's 0.75° out-of-plane change |
| Plate | Move only the eight plate marks as in the table study |
| Shared | Move the plate and both witnesses together by that same transform |
| Missing | Remove one independent witness |
| Encoder | Add 0.015 rad to the measured turret angle with a stationary plate |
| Coupled | Rotate all marks −0.015 rad about the arm base and add 0.015 rad to the measured turret angle |

Keep the same simulated tool trajectory, post-release depth bytes, target and slide readings across these conditions. A changed reference can only affect the measurement and interpretation. The coupled condition deliberately cancels the discrepancy in a separate sensor. It is a limitation check. A shared motion of all reference points can be indistinguishable from a change in registration. No method here resolves an arbitrary common change to all observations.

## Fixed reviewers

All reviewers require the same jaw evidence and scaled optical interval. Recompute the depth fit after applying any accepted planar change. A plate fit must satisfy the [original consensus checks](../table_witness/measure.py). The witnessed version also requires both surveyed witnesses in both eyes with a consistent expected position. When requested, check the independent depth plane before a planar correction and require the prior scaled registration radius at most 1 mm. An added margin sums this radius and the optical radius, and requires the predicted center plus its margin inside the 250 mm table survey disk. This sum is an engineering margin. There is no coverage claim for the combined interval.

| Reviewer | Required evidence |
| --- | --- |
| Raw | Original post-release optical and jaw decision |
| Plate | Apply an admitted plate fit without checking independent witnesses |
| Witness | Require the plate fit with both independent witnesses |
| Checked | Also require the depth plane and registration quality bound |
| Margin | Checked with the extra registration radius |
| Arm only | Raw plus the gripper consistency diagnostic without using any table marks |
| Independent | Checked plus the gripper consistency diagnostic after correction |
| Independent margin | Margin plus the gripper consistency diagnostic |
| Fallback | If arm only passes the **reference check**, use the raw reading even when it withholds. Otherwise require Independent. Never select by the resulting goal classification. |

For the supplementary consistency diagnostic, predict the top face of the 100 × 46 mm gripper bridge from the survey and measured angles. Compare measured pixels against the projected face across a grid of candidate in-plane translations. Discard rays with inadequate depth support or a nearer occluding surface. Require an adequate visible face, good silhouette agreement and all near-optimal offsets close to zero. Finite image edges and occlusion can force refusal. This diagnostic can veto a reference. It may never move the fitted tool toward the requested goal. Use the separate pilot and prior studies for implementation checks, then freeze code and numerical thresholds before the held trial.

## Outcomes

Freeze decisions from sensor records before attaching force, condition, true pose, actual contact or target identity. Include every hold, false target, mechanical refusal, contact, lost grip and failure. Use the original settled-transfer definition and 5 mm physical goal. The primary comparison is **Independent versus Raw under Both** on all matched starts. Report true and false confirmations, unconfirmed hits and paired effects with 95% intervals from 4,000 whole-start resamples. Separately compare Independent with Checked under Shared, and report the price on Nominal. Report all other conditions, the appearance-shifted cohort and the non-targets separately.

Measure reference availability and reason for withholding, measured position errors, true residual registration error in the surveyed disk, observed marker visibility and gripper fit quality. Time warm decisions from decoded sensor arrays. Exclude file access, physics, image synthesis, true poses and scoring. Preserve synchronized examples of a correction, a visible occlusion, an apparently successful but misleading registration if found, and any informative coupled failure. This remains a synthetic offline comparison with no support for moving hardware.

## Amendment after the software pilot and before the held starts

The first gripper pilot found that the bulk ray routine occasionally skipped visible parts of a raised gripper and the handle. The scalar ray on a discrepant edge agreed with the analytic face. The held study uses [scalar ray intersections](rays.py) for both depth and auxiliary occlusion. Retain all original optical thresholds and the original synthetic registration profile. The [separate sensitivity study](../release_render/PROTOCOL.md) compares the two renderers on the earlier releases.

Use a 0.5 mm grid from −24 to +24 mm on each gripper face axis. Require three finite exposures per ray. Classify a median depth within 5.5 mm of the predicted face along the inward normal as face evidence. A nearer surface is occlusion. A farther surface is background. Project each ray through the first 5.5 mm of the bridge to include its visible sides. Use the bounding rectangle of that short segment in translation space. Require 70 total observed face pixels, intersection over union at least 0.60 and all offsets within 3.5 mm of zero when the number of conflicting rays is within max(3, round(0.015 × observed face pixels)) of the best fit. Withhold for unsupported orientation or height, a joint limit or absent calibrated joints. This finite tolerance is a diagnostic choice, with no confidence-level interpretation.

The separate pilot compared side-wall depths of 0, 3, 5.5 and 7 mm and ambiguity fractions 0.005 and 0.015. The chosen depth matches the observation band. Including the side wall reduced the maximum plausible displacement on the 18 supported nominal pilot views. The larger ambiguity fraction forced a refusal on a misleading shared correction that the smaller fraction admitted. Neither development comparison enters the held measurement.
