# Can we improve the image where geometry is missing?

This is a follow-up to the [earlier camera replay](../RESULTS.md). The primary predictor leaves 13–20% of each route unsupported on average. It carries the last right pixel at those locations. A second image-only filter can use camera motion and neighboring measurements to propose a better intensity. Such an estimate supplies no additional range measurement. Preserve the original observation mask exactly.

## Partitions before fitting

Use the same local, pinned Devon Island stereo archives. Fit from section 21 with the [existing demo and buffer exclusion](../collect.py) and every second eligible target. Select epochs from every fourth eligible target in section 22. Use at most 2,048 uniformly chosen unsupported pixels per sampled interval. Do not use labels in choosing the pixel identities. Train a shared-weight mixture and a small per-pixel mixture on identical samples. Keep the geometry, motion and original appearance model frozen.

Reserve a new within-route comparison on section 08. This section is development data elsewhere in the repository. The [augmentation transfer check](../augmentation/PROTOCOL.md) has already inspected twelve 16-frame windows. Exclude all twelve and a 16-frame buffer on each side. Use every remaining contiguous block. Reset all history at its start. No score from those blocks has been used for this design. The blocks do not establish generalization to a new recording device, rover or field site.

Only after that comparison, replay the already studied sections 20 and 12 as **retrospective checks**. Check the existing camera identity, masks, frame scores, boundaries and refusals against the frozen primary evidence. Use either the original CPU path or the separately verified native implementation. Keep new comparisons on identical base predictions. Do not refit after any evaluation.

## Available information

Only the preceding measured history, motion from the current left exposure and fixed coefficients are available. The current right image enters scoring after every candidate is ready. Add the newly measured stereo pair to history only after scoring. Never insert completed intensities or extrapolated disparities into the map.

For each unsupported pixel find a nearby projected disparity, local foreground and background alternatives and a previous-right lookup under pure rotation. Use short reprojections into the previous pair and nearby current-left samples to propose candidate intensities. Invalid lookups are marked explicitly. The original prediction on every supported pixel must remain bit-identical. A refused track carries the previous right image in every arm. Retain gaps over three seconds as reset points.

Compare the following intensity rules only on the missing regions.

* Carry the old right pixel, matching the earlier predictor.
* Rotate the old right view, with the carry fallback.
* Warp the old right view at the nearest available disparity.
* Sample the current left where the nearest disparity maps in bounds, otherwise use the previous-right warp.
* Fit one global mixture of available candidates and a bounded correction.
* Fit a pixel-specific mixture and bounded correction using disparity, support, projection distances and photometric agreement.

## Criteria

The primary score is mean whole-frame absolute intensity error, in 0–255 units. Count failures in the whole score. Also measure mean error on unsupported pixels of accepted frames, coverage, conditional errors on the right border versus holes, block-level wins, losses, uncertainty and incremental serial cost. Time candidate construction and learned completion separately from base prediction, stereo update and scoring. Keep numerical measurements separate from host timing.

Prefer the pixel-specific filter for **offline display** only if it beats every control on both whole and unsupported image errors on the new section 08 blocks, wins more than half the blocks on whole-frame error against each control, and beats carrying on both older sections. Preserve all regressions. This is image recovery on a hand-pushed stereo cart. It cannot establish a gain in range, obstacle or route accuracy.
