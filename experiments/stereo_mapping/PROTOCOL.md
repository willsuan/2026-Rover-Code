# Can a local depth map predict the missing camera?

Use the University of Toronto [Devon Island traverse](https://asrl.utias.utoronto.ca/datasets/devon-island-rover-navigation/rover-traverse.html), a human-pushed cart with a 512 × 384 rectified grayscale stereo pair. [Camera calibration and archive hashes](../stereo_odometry/devon.py) and the [additional sections](../stereo_odometry/window/held.py) come from the existing replay. Keep all third-party data, generated images, weights and reconstructions outside the repository and distribution.

The experiment predicts the right exposure at time k from left(k) and the complete stereo history through k−1. The question is whether geometry and appearance transfer across a change of viewpoint during an isolated missing exposure. The current left image supplies substantial appearance and motion information. This is neither an unconditional future prediction nor an estimate of what can safely be driven over.

## Partition before fitting

* Section 21 supplies training examples. Reserve the development demo at source indices 48390–48437, leaving at least 30 frames either side out of fitting. Section 22 selects feature choices, fit settings and epochs. Section 08 may be used for development diagnostics. The demo was chosen visually for its boulders. It is excluded from all held-out claims.
* Freeze the model, masks, scoring and inclusion criteria before evaluating complete sections 20 and 12. These two routes have been studied in other experiments in this repository. They are held out for this mapping study only. Conditions, intrinsics and the traverse are related across sections.
* The source reader checks the named archives, capture order and expected records. Start with no map at each section, after any capture gap above 3 s or after a tracking failure. Report every such interruption. Do not use GPS, reference orientation, precomputed trajectories, future observations, or a global cloud as input.

## Replay and comparisons

1. Obtain a reciprocal semi-global disparity field in the last complete stereo pair. Estimate a metric left-to-left transformation using tracked corners and robust PnP from that measured field. Every geometry method uses the same transformation. Angular, translation, track-count and distribution checks can decline a step.
2. For the one-pair control, transport the previous measured field to the current right focal plane. Resolve near and far returns before averaging their projected samples. Sample the current left exposure at the corresponding subpixel locations. For recurrent geometry, start instead with the stored fusion of previous fields. No measured depth at k is available.
3. Compare direct rendering, a robust linear correction, a compact nonlinear correction using the current left patch, and a correction with additional histories. For the last model, project candidate points back into both previous cameras, constructing a short cost volume along the calibrated epipolar rays. Predict intensity and estimate error scale on supported pixels. Also compare carrying the last right image and copying the current left. Explain selection criteria and any ablation before the held runs.
4. Evaluate the right observation only after producing each prediction. Then allow the actual pair to update the map for the next trial, fusing consistent inverse depths, capping past weight, replacing inconsistent layers and aging unsupported returns. Each right exposure is hidden once. Multiple consecutive outages, if studied, must be separate trials with no such update during the gap.
5. The display cloud uses retrospectively merged *measured* surfels, with an observation interval per voxel. Never feed predicted images back into the map. A merged voxel can include later observations even if its first contributing time was early.

## Outcomes

The primary outcome is paired frame-mean absolute image error on the entire 0–255 canvas at native resolution. For an unsupported ray or a tracking refusal, hold the previous right pixel and count its error. Exclude only first exposures and gaps above 3 s. All geometry controls share that fallback. Also report comparison on the intersection of observed supports, coverage, and paired wins or losses. Rotate no masks or frames using reference information. A lower error on a convenient subset is insufficient.

Report the full correction's difference from the linear and current-patch alternatives separately on **both** sections. Use the additional temporal features for this task only if whole-frame mean error improves on each section. Describe uncertainty by retaining the same fraction of supported rays under each ranking. This comparison cannot justify a physical safety decision. Frame-level descriptive intervals must preserve temporal clustering. A repeated capture or neighboring pixel is not an independent site. Include losses, elapsed inference cost and the limits of a single camera installation.

No independent dense depth survey is used. Appearance error cannot certify map accuracy. Any comparison against stereo reconstructed from the withheld observations is a consistency check with shared errors and calibration. Keep all methods disconnected from commands.
