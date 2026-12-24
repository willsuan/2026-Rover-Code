# Can two short bursts resolve a shallow obstruction?

[Failure motivating the study](../grip_search/README.md) · [Previous spatial detector](../low_obstacles/README.md)

A 5–8.5 mm high block can produce just a few table returns. A block that the pads avoid can still strike the load when it is set down. These are different questions. Evaluate evidence quality first, then trace decisions through the free-body simulation and the independent release check. The two earlier development failures 75045003 and 75045006 remain diagnostic examples only.

## Information and candidate models

Use the same registered cameras, table plane and independently measured handle pose as the earlier comparison. For each exposure, estimate vertical offset and dispersion at verified background rays outside the handle strip. At every remaining pixel, accumulate height relative to that frame's plane with inverse variance weights. Reject isolated returns and high disagreement with the support plane. Preserve a support count. Bin the per-ray estimate in the measured tool frame, so multiple samples from the same pixel do not create additional spatial witnesses. The same initial five or final nine frames feed all new methods. No camera movement, direct object information or future contact is available.

Compare these detectors in addition to the previous geometric height veto.

* A matched local height statistic with per-frame uncertainty and explicit ray counts.
* A convolutional model that receives the same measurements and support.
* The identical network with two additional measurements of local color contrast at the actual measured pixels. Color may contribute to a veto only. It cannot supply missing depth.

Train both using the same eight-channel input size, distance feature, initialization, loss and augmentation as the [previous occupancy model](../low_obstacles/model.py). For the range ablation set both contrast channels to zero. Fit separate models from scratch and select each epoch by lowest development loss. Compare to the existing **frozen** height diagnostic. Make no design selection on the test results.

## Independent splits

* Training has 4 × 720 scenes. Development has 360. Balance across six styles and ten layouts. These comprise all six previous solid layouts, thin and low obstacles, plus two shares of the smallest blocks. Within each cell, alternate five and nine frames.
* Calibration has 384 independent empty scenes, both windows. For each new detector, compare the upper 95% order statistic of its largest value per scene including both pad strips and every observable cell in the measured search region. Previous height and registration criteria remain in force. Failure to obtain a calibrated score never means clear.
* Held inspection uses 720 more scenes balanced as in training. A separate 720 scene challenge has only the smallest blocks. Repeat this exact challenge with a static pattern added to the color images of both cameras, leaving ranges unchanged. Compare sensitivity to color distractions using paired observations. The extra texture is an image perturbation, not a structural obstruction or a claim of field realism.
* Mechanical comparisons use entirely fresh seeds. Keep data from preliminary or earlier runs separate. Exclude unregistered samples from model training. Report them when scoring. Test the exact deployed numerical reader on images using the full paired recording contract.

For the inspection comparison use nine fixed axial offsets in each window and independent reference overlap against the two finger volumes. Condition on sufficient observations and the original two clearance checks passing. Count **additional** missed overlaps and false vetoes over these measured, already accepted hypotheses. The primary contrast is the change in missed fraction from the per-frame statistic to the range network on the smallest blocks. Compare color plus range to range separately, including false vetoes under added texture. Resample complete scenes 4,000 times for paired intervals. Report precision and recall of predicted half-cell occupancy separately. An absence of contacts or calibration errors in simulation gives no hardware bound.

## Downstream check

Retain only candidates that passed the earlier same-window inspection and height veto. Add observed hazard cells from the source table to the original landing background without removing any original points. Search the same bounded landing orientations and offsets. Separately reject a candidate at pickup when its measured finger strip contains a hazard. The cameras do not generally see the entire receiving area. As before, the rest of that area is assumed surveyed empty in this fixture. This assumption and wall clearance along the path must be tested physically before any real use.

Freeze the remaining mechanical comparison before its first independent test. Include the unmodified earlier policies, an isolated landing change, the combined pickup and landing change, abstentions, contact at any stage, release evidence, grip loss and negative objects. Any gain on ordinary layouts must be assessed alongside regressions on tiny obstacles. No approach here is an actuator interface.

## Preselected transfer comparisons

The earlier wider search chose another grip in 172 of 288 small-block trials. Of its 13 unintended contacts, 10 involved the load around placement and three involved a pad at pickup. The earlier group is excluded from the experiment below. A blanket exclusion of the measured source area is an important control. Its impact can be compared with the cost of modeling individual obstructions.

Make all downstream choices on the `first` proposal of the [wider search](../grip_search/PROTOCOL.md). Keep `height` and `first` unchanged for comparison. No new pickup coordinates are eligible. If the earlier search produced no proposal, stop for all additional methods. Keep the original two-view evidence, intrusion checks, measured landing background and every original placement constraint. There are four added landing rules.

* `region` excludes the entire measured source rectangle using a dense 4 mm sampling of its interior and edges. This tests whether a conservative buffer is sufficient without trying to recognize individual obstructions.
* `temporal`, `range` and `color` add the flagged outer cells of the corresponding detector in the same measured frame. Use the full recorded height veto from the previous search before considering any change to landing.
* For the three detectors, also record a combined variant rejecting that same placement if an active cell falls in its observed finger strip. The original search may have moved the grip away from the block. Evaluate at the resulting section. Never ask a model for a second attempt after this veto.

Reuse an identical physical rollout when the grip, landing offset and rotation are identical. For each decision record proposed, rejected and verified counts. Count arm contact separately from grip loss, and retain the first colliding geometry, time and placement turn. Label a strike by the recorded body, not by inferring an unmeasured causal mechanism. Negative tools are never moved.

Use 720 new small-block trials in two balanced sets, 384 thin or low block trials, 432 solid trials and 432 negative trials, balanced by acquisition style. The main contact comparison is `range` landing alone versus `first` on all small blocks. Also report completion fraction on all scenes, the effect of adding its pickup veto, the region comparison and color versus range. Use 4,000 whole-scene paired bootstrap resamples. Count a refusal as no verified delivery. Check the earlier height-only result on each cohort for adverse events when expanding the number of physical trials. Do not pool the earlier tests or the deliberately tiny pilot into the result.
