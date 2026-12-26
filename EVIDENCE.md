# What to keep testing

[Offline setup](tools/offline/README.md) · [Subsystems](OFFLINE.md) · [Rehearsal](tools/rover_lab/README.md) · [Playback](tools/drive_review/README.md)

Start with a failure a teammate can repeat. Use the original inputs, inspect the first differing decision, and compare both executions against evidence the decision could not see. The results below come from different experiments. No result qualifies a real rover, and combining their best scores would give a misleading picture of a mission.

## Short reviews

| Question | Open | Try |
|---|---|---|
| How do seven drives from one pose diverge? | [Seven drives](tools/drive_review/film/choices/README.md) | Compare the same request with the six alternatives. Check where the simulated chassis goes, then inspect a generated exposure beside the simulator measurement. |
| What can be known before departure? | [Before the wheels turn](tools/drive_review/film/README.md) | Watch where the camera has support and where it predicts missing terrain. Compare that evidence with the actual contact geometry. |
| Does asking for zero speed always remove a strike? | [After the warning](tools/drive_review/film/stops/README.md) | Find the rear strike prevented by an early change. Compare the front strike caused by one. Alter the intervention time by 20 ms. |
| How does wrist angle change placement? | [Five millimetres](tools/drive_review/film/wrist/README.md) | Keep a common grip. Change the release, compare motion times and inspect decisions that still miss the 5 mm requirement. |

[Sightlines](tools/drive_review/film/sightlines/README.md) follows the wrist review. It shows why uncovering more print sometimes makes the mark harder to decode. [Dropped frames](experiments/precision_control/RESULTS.md) and [velocity feedback](experiments/precision_control/velocity/RESULTS.md) explore arrival, settling and contact on independent closed-loop trials.

These reviews use simulation. They are selected explanations. Every scored comparison below includes the corresponding failures and refusals. The browser builds work offline after preparation. A separate [measured heading review](experiments/stereo_odometry/sky/RESULTS.md#inspect-the-failure-on-the-same-scale) uses the University of Toronto's pushcart survey with injected faults clearly separated.

## Recorded vehicles and cameras

- [Different surfaces](experiments/field_response/RESULTS.md). Fitted dynamics transferred more reliably than a recurrent residual across three vehicles in DRIVE. With only four labeled maneuvers, adapting to the new surface hurt. Keep the [compact predictor](experiments/rover_world/RESULTS.md) as a same-condition comparison.
- [Grass to gravel](experiments/track_transfer/RESULTS.md). On a separate Husky data source a residual over delayed, saturated motion reduced mean two-second error by 17.1 mm on the held gravel site. Its predicted 90% range covered only 69.3% there. The extra embedding loss provided little measurable improvement. A [delayed monitor](experiments/track_transfer/calibration/RESULTS.md) raised estimated range coverage to 84.7% on the same records and still fell short. For [CPU replay](experiments/track_transfer/native/RESULTS.md) the same three fits evaluated seven plans in about 0.16 ms at the median on one laptop.
- [Stereo tracking](experiments/stereo_odometry/trails/RESULTS.md). Detecting fewer features at reduced resolution saved work. Bearing drift still accumulated. [Independent heading](experiments/stereo_odometry/sky/RESULTS.md) improved horizontal error on two further routes while height deteriorated on one. A persistent 3° fault reversed the advantage on the shorter route. No independent sun sensor has been confirmed on the CU machine.
- [Distant bearings](experiments/stereo_odometry/distant/RESULTS.md) reduced horizontal RMS from 20.01 to 2.86 m and 7.32 to 1.21 m on two previously studied recorded sections. Review [the pitch and time controls](experiments/stereo_odometry/tilt_timing/RESULTS.md) before combining this with independent direction sensors. A [glare experiment](experiments/stereo_odometry/bearing_light/README.md) recovered more updates and increased endpoint error during development.
- [Missing right images](experiments/stereo_mapping/RESULTS.md). Reusing recent geometry improved image reconstruction across 4,207 isolated missing exposures. Depth consistency worsened. Never count a generated pixel as measured clearance.

## Simulated motion and world models

- [Half-rate camera](experiments/precision_motion/RESULTS.md). A learned correction on stereo geometry reduced mean endpoint error on low-progress starts from 32.35 to 17.76 mm. Slower worst-tail updates and moving glare are open problems. Replay [the sensor timing and appearance interventions](experiments/precision_motion/REPLAY.md).
- [Action consequences](experiments/action_latents/README.md). Evaluate a small recurrent model, action-conditioned latent prediction, direct and search-based choices, and distillation on the same menu. [The training comparison](experiments/action_latents/TRAINING.md) separates source-only models from optional frozen video features. [The cluster guide](experiments/action_latents/cluster/README.md) describes staging, resources and validation.
- [Held choices](experiments/action_latents/RESULTS.md). The primary model made 376 useful selections versus 270 in 2,048 starts, with 1,380 holds. Wrong images led to 31 strikes. See [what ran](experiments/action_latents/REFERENCES.md), [runtime](experiments/action_latents/efficient/RESULTS.md) and [what changed without wheel sensors](experiments/action_latents/missing_rates/RESULTS.md).
- [Imagined camera](experiments/action_latents/imagine/RESULTS.md). Accounting for common brightness changes improved calibration of four small synthetic frames. [Adding generated targets](experiments/action_latents/augmentation/RESULTS.md) gained just one useful drive over reflections. [First-impact mixtures](experiments/action_latents/impact/RESULTS.md) also failed their primary comparison.
- [Fresh suspension trial](experiments/action_latents/envelope/RESULTS.md). Predicting clearance along a swept path recovered many decisions, but introduced contact. The [image-pair check](experiments/action_latents/alignment/SELECTION.md) reached calibration only. A complete camera substitution can fool both geometric and learned screens.
- [Swept suspension](experiments/swept_clearance/RESULTS.md). The candidate struck less often overall, yet more often among requests both policies accepted. Keep refusal counts visible. An additional [fallback search](experiments/swept_clearance/RESCUE_RESULTS.md) caused two new strikes. The [paired route selector](experiments/swept_clearance/GATE_RESULTS.md) changed which requests struck even when totals matched.
- [Warning](experiments/swept_clearance/WARNING_RESULTS.md) and [intervention](experiments/swept_clearance/STOP_RESULTS.md). In the independent block, requesting zero speed immediately caused two new strikes for the swept planner and lost ten arrivals. Keep the warning passive. See [command lifetime tests](tools/lease_v3/CADENCE.md) for the separate timing issue.

## Simulated manipulation

- [Complete placement trial](experiments/arm_pipeline/RESULTS.md). Reconsidering the wrist and the grip raised true confirmations from 73 to 83 on 192 matched requests. A shared reference error increased false confirmations from three to four. [Camera movement](experiments/sightlines/RESULTS.md) gained no reads despite revealing more print.
- [Release prediction](experiments/arm_direct/RESULTS.md). Choosing a camera-based offset barely changed 5 mm placement. Correcting a [shared reference error](experiments/table_witness/RESULTS.md) mattered much more on shifted mounts.
- [Wrist search](experiments/wrist_search/RESULTS.md). With final orientation free, nine angles recovered as many placements as 41. The more conservative primary variant recovered fewer. Check travel time, earlier holds and actual verified placements.
- [Post-release evidence](experiments/optical_release/RESULTS.md). The tool can move after the fingers open. The jaw can also remain closed on a well-placed tool. Inspect both and retain ambiguity near the edge. [Carrying the same admitted pair forward](experiments/camera_runtime/RESULTS.md) reduced duplicate work without changing decisions on the measured bench cases.

## From the bench to the team

First reproduce the [stationary camera setup](tools/rover_lab/camera_setup.md) and [recording checks](tools/rover_lab/sensor_bag.md) on approved recordings. Supply the installed calibration, independent reference, actual feedback, exposure clock and transport timing. Mark missing information unavailable. Use held locations and score the existing baseline before comparing a learned model. Keep unrelated drives, station work and model training outside the command boundary. The experiments contain no authority to enable motors or the arm.
