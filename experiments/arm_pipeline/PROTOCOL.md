# Does an improved pickup and release survive a complete measurement?

The [free-heading study](../wrist_search/RESULTS.md) and [grip reconsideration](../grip_recourse/RESULTS.md) found extra accurate releases separately. A physical release can still move before the last camera observation. A valid final placement can be missed by the observer. A misregistered sensor can make an inaccurate placement look acceptable. Test all three issues on the same independent requests.

## Freeze four decisions from one source

Use the existing two stationary RGB-D streams, the published camera residual and a handle-center marker uniform in area in the 12 mm receiving disk. Keep all earlier identity, sweep, depth, approach and footprint checks. The receiving task explicitly allows a turn through [−1, +1] radians. No experiment establishes feasibility for a task that requires a particular final orientation.

| Policy | Already admitted grip | Grip withheld for leverage or paired color |
| --- | --- | --- |
| Fixed | Existing [projected release](../arm_direct/README.md) | Keep hold |
| Turn | Existing nine-angle wrist search when the original forecast exceeds 5 mm | Keep hold |
| Contact | Fixed | Existing first passing alternate contact and projected release |
| Combined | Turn | Contact |

Every other hold stays held. The two changes apply to disjoint starts, so any combined difference must equal the sum of their separate differences on an additive count. This is a check on routing, not evidence of an interaction. Use the exact earlier thresholds and model weights. Save a blinded receipt of every policy before starting simulation. No branch can inspect material, true object mask, disturbance force or measured result when choosing a pose. A replacement must still pass all of the [original rechecks](../grip_recourse/PROTOCOL.md).

## Compare complete transfers

Use fresh starts from the [same synthetic arm families](../arm_futures/PROTOCOL.md). Take 192 matched, 128 appearance-shifted and 72 non-target requests beginning at seeds 1299100000, 1299101000 and 1299102000. Develop and check software on 12 requests per family starting at 1299120000 with the same spacing. Freeze the trial program before using the new evaluation seeds.

Run each distinct selected command once per request. Reuse its observations across policies choosing that command. Record any wrong-tool proposal without moving it. On a changed turn check for identical pre-departure histories when both commands reach that stage. Preserve the original independent custody and contact checks. Apply the same hidden [randomized post-release force](../release_mixture/PROTOCOL.md) to every eligible branch of the same request. Never resume an interrupted physical transfer.

Use the checked scalar renderer. Assess the same five post-release samples per eye, slide evidence, surveyed references, ordered servo readings, independent log of the held request and earlier stationary depth. Use the [learned mismatch veto](../static_witness/README.md) with the published model. Compare the optimized result against the earlier exhaustive observer, including all evidence and refusal reasons. A numerical discrepancy fails the execution comparison. Score custody, contact, settled pose and visibility separately after locking diagnostic decisions.

In addition to nominal observations, repeat the review on the same physical endpoints with both lenses rotated by 0.015 rad and with stationary cameras but coupled marks, encoder and held-request error. Use the [earlier paired sensor conditions](../static_witness/PROTOCOL.md). These are stress controls. Never pool them as additional independent releases.

## Score all starts

The primary comparison is **combined minus fixed true confirmations over all 192 matched requests** on nominal sensors. Require the independent physical record to establish a verified, visible, settled release within 5 mm and the measured observer to confirm it. Count all other confirmations as false. Show 95% paired percentile intervals with 4,000 whole-request resamples. A gain is inconclusive if its interval includes zero. Flag any increase in observed unintended contacts, losses or false confirmations as a tradeoff even when true confirmations rise.

Report every group's proposed and held requests, mechanical refusals, unintended contacts, other failed transfers, grip losses, placements before and after disturbance, withheld observations, false confirmations, missed hits and changes in individual branches. Keep appearance shift, non-targets and the stress controls separate. Compare a gripper-only reading and the uncorrected paired optical reading on the nominal observations. No simulated result authorizes motion or establishes a field success rate.

Time decoded planning and post-release review separately on one host CPU thread. Use on-demand stationary depth as the primary optimized path. Also measure eager source preparation, with and without its setup charge. Include early refusals. Rotate execution order. Keep physics, sensor rendering and ground truth outside the measured calls. Export an illustrative change and preserve an adverse observation if available.
