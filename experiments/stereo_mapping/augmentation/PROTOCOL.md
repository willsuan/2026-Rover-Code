# Does a spatially coherent simulation improve the camera models?

This is a controlled augmentation experiment. A procedural scene supplies two independently rendered camera views, moving patches of light, material variation, atmospheric extinction and lens failures. This is domain randomization driven by scene geometry and a clock. There is no pretrained video generator, learned transition model or image conditioning on an outside recording.

## Lock the design before the fit

The earlier [procedural comparison](../PROCEDURAL.md) established an image predictor and separate geometry classifier. Keep the optics, motion family, input features, architecture and losses. Start all coefficients from scratch. Use new terrain, material, motion and sensor seeds in each role.

| Role | Site seeds |
| --- | --- |
| Development illustrations | 2027 |
| Training | 211, 223, 227, 229 |
| Epoch selection | 233, 239 |
| Held comparison | 251, 257, 263, 269, 271, 277 |

For each site use three 16-frame clips starting at offsets 0, 34 and 68 in the 84-frame path. Reset motion and depth at each clip start. For training and selection, assign each clip to one of lighting, haze or sensor faults, cycling the assignment across sites. Render all three streams below from the same camera instants and independent binocular intersections. Use the same random noise draws across controls.

1. **Clean** uses only the original optics and read noise.
2. **Global** applies an exposure gain and a spatially uniform airlight mixture with global coefficients taken from the corresponding simulated fields. Include the same lens and readout effects as the spatial variant.
3. **Spatial** evaluates local texture and moving cloud shadows in world coordinates. Dust dims surfaces by range. A lens occlusion stays in sensor coordinates. Both cameras see the same animated fields from their own viewpoints.

Each training arm gets one clean half and one additional half. The additional half is either an exact repeat of the clean data, global augmentation, or spatial augmentation. This gives an equal-update repeat control. At each transition sample up to 2,048 projected right pixels uniformly from the intersection of the three supports. Match pixel identities across all arms. If any stream refuses, omit that donor interval from **all** arms. Report omissions and realized budgets. The clean control thus shares a sampling mask with the augmented sets. No label affects the mask.

Use the fixed 18-epoch CPU recipe and the same initialization and minibatch order in each arm. Select the best epoch separately for brightness and geometric reliability on the same balanced three-stream validation pool. Freeze all coefficients together before any held scoring. Save the training identities, numerical model, protocol and source digests. No per-condition selection.

## Held trials

Use **all** three clips and **all** five test environments at every held site. Vary the scenario fields and increase challenge severity relative to training. The compound condition combines disturbances never jointly used for training.

| Environment | Intervention |
| --- | --- |
| Clean | Unchanged camera response |
| Lighting | Nonuniform moving shade and world-space material changes |
| Haze | Increased range-dependent extinction |
| Sensor | Left lens smear, bad columns, increased blur and noise, one black left frame midway through each clip |
| Compound | Lighting, haze and sensor faults together, including the blackout |

For each stream, share the exact motion, map and support among all three frozen models. Present only the previous stereo history and the new left exposure. Finish all forecasts before the current right image or simulator labels are scored. Then update from measured stereo. The measured black image stays in the history for the following interval. Count every refusal. At refused or unsupported pixels, use the previous right value for the whole-image score. No controller, shared pose oracle or feedback of synthetic estimates into the map.

The primary scores compare the four perturbed conditions equally within a site, then weight the six sites equally. The site is the comparison unit. Report each condition including clean separately. Do not count successive frames or adjacent pixels as independent trials.

* **Image** uses whole-frame absolute error on the 0–255 scale. Also report supported error, observed coverage and mean half-width of nominal central 90% Laplace intervals.
* **Geometry** uses the Brier score of the predicted probability that the uncorrected projection hits a finite surface within 1 pixel of disparity and 10% relative axial depth. Include false sky support. Report error at 70% retention, coverage at score ≥0.95, failure among accepted rays and disparity residual on finite surfaces. Geometry scoring requires supported rays, so publish support and refusals alongside it.
* **Adoption** is separate for each score. Prefer spatial augmentation only if its perturbed mean is lower than **both** controls, it improves on both in at least five of six sites, and the clean mean rises by at most 2% relative to clean repeat. Otherwise retain the comparison and decline that recommendation. Inspect calibration and individual failures even on a win.
* **Cost** records one-thread wall and process CPU time for simulation, fitting and inference. Rotate model order within each clip. Separate common feature extraction and measurement from the two learned heads and the scorer. This is a laptop test.

## Additional recorded check

Use the pinned Devon Island section 08 from the [recorded comparison](../README.md) as an exploratory camera-domain check. Section 08 belongs to the repository's development partition and has been seen in earlier work. Its pixels are absent from all six training and selection sites. Use 12 evenly spaced, non-overlapping 16-frame windows. Hold the right exposure and reset after gaps over three seconds. Compare the same synthetic-only models without adaptation, plus carrying the previous right and sampling the current left at the projected disparity. The surveyed cart has no per-ray depth truth. Do not report geometry calibration for this check. Keep archives and derived data local.

These experiments test isolated missing right images inside multi-frame clips. They cannot establish rover field performance, collision risk, task completion or manipulation reliability. A few sites from one engine and one recorded cart traverse do not establish general deployment transfer.
