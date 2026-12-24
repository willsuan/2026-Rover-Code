# Recover metric precision between widely spaced images

[Why the first 5 Hz reader fell short](../keyframe_motion/RESULTS.md) · [Direct image alignment](../ground_motion/README.md) · [Plane hypothesis](../visual_motion/reacquire/alignment.py)

The previous reader reduced low-progress endpoint error and computation, but ordinary trajectories were worse. On the 512 ordinary diagnostic drives the horizontal error averaged 11.80 mm on intervening steps and 11.89 mm on measured steps. The RMS two-step displacement error was 3.10 mm versus 1.39 mm for the targeted reference. A changed mount greatly increased error. These earlier drives are now diagnostic only.

## Hypothesis

A broad two-eye search can resolve large displacement and a local image registration can recover metric precision. The two need different error models. Estimate a temporary ground geometry from simultaneous stereo when available. Keep declared calibration immutable. Fit motion from consecutive observations in both directions, conditioned on integrated body rotation. Reject weak or inconsistent refinements. Compare with a learned mixture that can exploit temporal consistency and preserve recovery across a blind interval. Also measure what happens between pairs on low-progress drives. A position jump must never be differentiated to produce a motor command.

No wheel sensors or reference observations as inputs. Use issued drive requests, the initial measured up vector, angular rates and the launch and even stereo pairs only, exactly as in the previous 5 Hz study. All observations are causal. Never substitute an odd image for an absent pair. Explicitly count missing evidence and track fallback drift. Keep labels for scoring and supervised fitting separate from estimator inputs.

## New test splits

* Draw three new batches of 4,096 physical trajectories using seeds 741251, 741259 and 741263. Within each, keep 128 uniform and 128 low-progress motions by [the previous physics-only rule](../slip_recovery/screen.py). Use the same case construction as [the earlier low-rate reader](../keyframe_motion/cases.py) for paired appearances. Render all 768 motions with nominal, striped, weak-texture and blurred/misaligned optics. Add an eight-exposure outage to the nominal appearance in a separate evaluation.
* For the first 64 in each stratum of each batch, also test a camera raised by 50 mm, lowered by 35 mm, pitched by another 0.04 rad and entirely blind. Keep each paired physical history, nominal texture seed, drive commands and gyro identical. Any additional diagnostic appearances are exploratory. Use a separate seed 741269 for 768 ordinary drives. Total planned comparisons are 6,144 replays of 1,536 motions.
* Small wiring checks use 741271, 741281, 741283 and 741287. Training and model selection use other draws. Earlier test cases may diagnose the previous approach. Do not select a candidate, iteration, threshold or weight using the new test archive. Document learning and lock the selection before scoring the comparison. Record validation evidence, any extra training data and conventional controls. Verify generated inputs, fitted weights and outputs in separate runs.
* All references see the same input history wherever their schedules overlap. Include the original 10 Hz targeted dual model, the frozen 5 Hz filter and a conventional rule using the refined observations. Compare the selected new method against the 10 Hz reference in particular. Apply all checks to the selected candidate. Do not swap to a different row after scoring.

## Decision

Measure horizontal endpoint and mean path error over 50 outputs per drive. Pair by physical motion. For the primary comparison average the four uninterrupted endpoint distances on each low-progress motion before forming a difference. Require the upper end of a paired 95% bootstrap interval to be below zero. Use 4,000 paired whole-motion draws for this and the separate uniform and ordinary comparisons. Also report the 95th percentile, worst case, changes over 80 and 200 mm and mean errors on each view. Record the intervening steps separately.

For further simulation of steering, require **all** of the following.

1. Pass the primary comparison. Add at most 2 mm to mean endpoint error on ordinary drives and at most 2 mm on the uniform group.
2. Add at most 2 mm to mean path error in each of the three main groups. Improve mean low-progress outage endpoint error. Do not silently discard failed inputs or regress to using reference poses.
3. Save median total runtime in both paired passes on identical inputs versus the 10 Hz reference, with initialization, image processing, measurement checks and all updates inside the timer. Record the maximum and upper-tail latency separately. Regenerate the images and compare the timed positions against the archived predictions.
4. Report each mount shift separately. Treat any increase over 5 mm versus the 10 Hz reference in mean endpoint error on a shifted group as a deployment limitation. Keep an independent mount check mandatory regardless of score.

A passing simulation advances the model to a separate controller experiment only. Retain the existing tracker for comparison and the command deadline independently. Simulation under planar projection cannot establish performance on unmodeled topography, real cameras or onboard computers.
