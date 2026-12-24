# Choose a filter without using the test motions

[Comparison and success criteria](PROTOCOL.md)

Each incoming usable edge proposes **past estimated offset + measured displacement correction** in the launch frame. The prior proposes the previous offset. Take a convex combination of the three proposals. Add it to dead reckoning for the current pose. Carry the offset through intervening steps. Never adjust a past output. Never feed in the reference trajectories, timestamps within the run, sampling condition, terrain or physics identifiers. No angular or velocity correction.

## Alternatives

* Use no camera, a fixed strong-match rule preferring the longer match, and a grid of constant gains on strong matches. For the grid, first interpolate toward a short match, then toward a long one. Search 0, ¼, ½, ¾ and 1 for both gains. Include previous-only, intermittent and frequent long matches. Use all three time patterns for the fixed rule too.
* Fit small causal networks for previous only (`short`), intermittent (`sparse`) and frequent (`dense`). Compare a frequent two-edge network without recurrence (`instant`). Fit variants of each recurrent schedule that can also model a small residual error (`short_bias`, `sparse_bias` and `dense_bias`). Retain all results including failures.
* Inputs are body measurements in the last two intervals, image availability, each available edge's camera measurements and support flags. Drop every disabled edge **before** computing an input. Normalize on training examples only, clip and explicitly mask missing edges. For recurrent models also compare the sum of five complete short corrections to the measured one-second correction when all are available. Use the current heading to express their difference.
* The network predicts scores for the three proposals. Apply a softmax with an exact zero on invalid edges. Only the bias variants may add a residual. Bound its length by 4 mm per update multiplied by the visual contribution. With no match every method must exactly preserve the previous offset. Yaw is always the integral of the same body rotation estimate.
* Fit end-to-end through the causal offset calculation. Optimize smoothed distance for the whole trajectory and terminal point, with an extra term for large deviations. Use a fixed seed, AdamW, gradient clipping, a cosine learning rate and 36 epochs per full fit. Refit in an independent process. Check the array-only deployment reader against training outputs. Store numeric weights with a checked schema.

## Decision

Use **one score** for selecting epochs, gains and the final filter. Within each development group, combine mean final error + 0.25 × 95th percentile final error + 0.5 × mean path error. Average over appearances of each motion before taking these statistics. Mix the resulting scores with weights ½ low-progress, ¼ uniform and ¼ mixed. Break ties in favor of fewer long matches, then a fixed rule, then the earlier candidate. Freeze the winner and the full comparison before test scoring. A gain from adding a second image comparison has to clear the separate computation criterion in the protocol. No learned architecture gets a guaranteed place.

Report a separate **diagnostic** interval for the winner if possible. Use only calibration motions for the final quantile and use one observation per motion, including all four views together for paired motions. Do not feed this diagnostic to steering or use it to change the filter.
