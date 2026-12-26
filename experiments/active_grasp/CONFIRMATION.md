# A second check before proposing a grip

## Why run another study?

The first [stationary-shape experiment](PROTOCOL.md) improved transfer count on the high-dropout small blocks from 143 to 212 of 360. But there were nine unintended contacts with the new method and four with the baseline. The original guard still missed some low obstacles. Those episodes now count as development evidence for this separate question.

Several of the missed blocks had compact changes in color at the same table location in both views. Others had a brightness edge in only one view with elevated ranges at the corresponding points. This suggests an **additional veto** that can only withdraw a proposal. It gets no new image and cannot move a grasp point, choose another landing or reinstate an earlier refusal.

## Evidence and calibration

Project a 2 mm grid at a nominal elevation of 7 mm into both calibrated cameras. The grid spans 86 mm on either side of the registered center along the shaft, and 25–47 mm to each side. Each ray needs at least two direct observations close to the support plane. Exclude sightlines passing within 19 mm of the centerline at the nominal 32 mm top of the handle. Check both finger strips at the actual proposed pose. Require at least 40% paired support on each of the two sampled strips.

At a measured pixel take the signed difference from a 5 × 5 Gaussian-smoothed brightness image and two orthogonal color differences. Center and scale each on observed table-like pixels in that camera. Use a robust dispersion estimate with a 1.25 intensity-unit floor. For signature vectors `a` and `b`, use the positive part of their dot product divided by the larger norm. This equals the weaker magnitude times the positive part of the cosine between the two signatures.

The second score allows a strong edge against a different background. Use the larger signature norm, capped by the *sum* of the two standardized measured heights. Heights are centered per camera and normalized by robust scatter with a 3.5 mm floor. A negative return reduces the sum. Keep the larger of this score and the paired appearance score. Neither is a probability. For each score take the maximum inside the inspected strips. Unsupported corridors always veto.

Use 384 new stationary, high-dropout scenes containing a target and no obstruction, beginning at seed 1281000000. Retain only supported nine-frame guarded proposals. For each score separately, use order statistic `ceil(0.90 × (n + 1))` of those maxima. The calibration population is conditional on that proposal and scene distribution. A changed camera, plate texture, offset policy or obstacle population changes the false-veto rate. The 32-scene calibration pilot beginning at 1281001000 is separate and uses its own illustrative limits.

## Frozen comparisons

Keep the full [identity, grip and mechanical checks](PROTOCOL.md). All five-frame decisions stay unchanged. On nine-frame proposals apply the following comparisons, keeping each unmodified source as a control. Arm motion remains exclusively simulated.

| Additional check | Proposal source | Additional reasons to hold |
| --- | --- | --- |
| `appearance` | Guarded | Paired appearance or insufficient observations |
| **`corroborated`** | **Guarded** | **Paired color and range or insufficient observations** |
| `all_sites` | Stationary, with rearward retries | Same second check |
| `smoothed` | Learned ablation allowing a rechecked sweep | Same second check |
| `smoothed_forward` | Same learned ablation | Same second check plus refusal of new rearward grips |

The last two test a riskier decision that can overrule the earlier scattered-return check. Compare them as diagnostics. Only the first two preserve the primary experiment's raw sweep and restriction on rearward retries.

Use fresh scenes starting at 1281100000, spaced by 1000 between groups in the order below. Separate 12-case pilots start at 1281120000.

| Group | Count | Distribution |
| --- | ---: | --- |
| Small | 360 | High dropout, small blocks only |
| Stress | 144 | High dropout, equal low and thin layouts |
| Solid | 144 | High dropout, six layouts including empty and pinch |
| Mixed | 144 | Six appearances with small, thin, low and solid layouts |
| Negative | 216 | Twelve non-target categories, six appearances and three layout realizations |

The primary comparison is verified transfers with `corroborated` minus the original `baseline` on all 360 small-block scenes. Count every initial refusal. Report both new and prevented contacts, grip losses, score differences and 95% intervals from 4,000 whole-scene resamples. A gain with new contacts or losses leaves an unresolved tradeoff. Compare `corroborated` to `guarded` separately to measure the cost and benefits attributable to this veto.

Repeat **only the extra screen** after adding the [previous color pattern](../near_surface/archive.py) to both cameras. Freeze the underlying proposal, depth, registration and motion across this intervention. Report changes in acceptance on the same nine-frame guarded proposals. This measures one detector's sensitivity. It does not simulate driving, moving hardware, changing geometry or a full replay of the perturbed photographs.
