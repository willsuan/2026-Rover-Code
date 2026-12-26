# Keep a distant bearing when illumination changes

[Previous distant tracker](../distant/RESULTS.md) · [Paired image interventions](../exposure_transfer/PROTOCOL.md)

On the [University of Toronto Devon Island recorded pushcart](https://asrl.utias.utoronto.ca/datasets/devon-island-rover-navigation/rover-traverse.html), the preceding independent distant bearing reduced long-range direction error under multiple conditions. Credit P. T. Furgale, P. Carle, J. Enright and T. D. Barfoot, *The Devon Island Rover Navigation Dataset*, 2012. On section 12, artificial glare reduced the number of usable angular updates from 303 to 100 of 342 opportunities. The endpoint under glare was still 37.04 m off horizontally. The trials here are motivated by that failure. They are retrospective and cannot establish transfer to a new route or rig.

## Conserve the camera estimate

Use the same original, paired glare, unequal exposure and common veil streams from the [adaptive reader](../exposure_transfer/README.md). Retain the unmodified camera as a comparison and the previous Joint distant update as the **primary control**. Check all camera outputs, timestamps, incoming images and conditioning states against immutable earlier records. Keep the original signed correspondence logic independent from the metric depth mask. Use the prior spread, confidence, consistency, correction and rejection logic for the [Joint angle fit](../distant/angles.py). No true positions, launch attitude, direction sensors, future imagery, scene labels, clean twins or fault flags enter estimation.

Measure new bearings at the existing nonoverlapping 1.5 m net camera displacements. Keep every camera displacement and all earlier output turns. Restart on any missing or rejected camera motion, discontinuity in the camera clock, relative turn reaching 0.25 radian or more than 40 intervals. A failed angular update does not reject a camera step. Permit a bounded retry from an earlier keyframe only across consecutive failed angular updates. No successful baseline may overlap a previous accepted one.

## Controls

* **Native** uses the same bidirectional Lucas–Kanade check and signed stereo acceptance tests with an independent C++ implementation of the horizontal correlation. Preserve four extra intensity bits when sampling subpixel patches. The stereo calculation changes numerically. Keep the original Joint measurement as a separate reference.
* **Gain** uses direct registration with unknown local exposure gain and offset, robust residuals and reciprocal patch tracking. This alternative assumes a translational warp of each patch.
* **Warp** includes the predicted affine deformation of a locally fronto-parallel patch from camera motion and starting disparity.
* **Plane** also projects out a local image brightness gradient on both sides of a temporal match. A smooth change across a small patch need not be interpreted as image motion.
* **Bridge** uses Plane and saves up to two rejected anchors. At the next opportunity try the longest still-valid span first, falling back to the shorter spans if necessary. Reset all pending history at any accepted update. Preserve all gaps and the same eligibility bounds.

If a development failure motivates another variant, declare it separately and preserve all prior alternatives. Freeze all parameters, diagnostics and the choice before evaluating new exposures on either retrospective section. Use one CPU worker and record time in both orders. Keep all raw and altered camera frames, tracks, exposure times and trajectories private.

## Development and test decisions

Use recorded images on 22, 08 and 21 and the three paired artificial streams on 22 for development only. Use [the previous rotation-invariant shape loss](../distant/PROTOCOL.md) over the same 10 m leg pairs with 10, 25, 50 and 100 m start spacing. Give half the weight to the mean on the original recordings and half to the mean of the three disturbed streams on 22. Choose the lowest-cost new alternative and require at least a 5% reduction against Joint overall, at least 10% lower disturbed mean and no more than a 10% increase in original mean. Preserve a failed choice as a diagnostic.

Use all four streams on both previously studied sections 12 and 20. Compare the selected correction to the previous Joint under factory calibration. On each section require at least 20% lower horizontal RMS and p95 absolute 10 m bearing errors under glare and separately on the mean of the three disturbed streams. On every stream permit no more than the larger of 10% or 0.10 m growth in horizontal RMS and endpoint, and at most the larger of 10% or 0.1° increase in p95 bearing error. Preserve camera coverage, introduce no new metre-scale step errors, allow no more than 2 mm increase in median or p95 absolute 10 m chord error, 10 mm in 25 m p95 or two percentage points lost in 10 m success. Retain spatial endpoint and timing diagnostics, route profiles and a secondary comparison at the common previous distance multiplier. Never retune on 12 or 20.
