# When direct tracking follows a moving light

An independent, offline simulation experiment. This does not change the [released estimator](../online.py), its selection or its earlier verdict.

## Evidence before the new draws

The original moving glare replay exposed a large failure on low-progress drives. This is now diagnostic data. On one failed step, a broad search within 4 mm of the correct displacement became a direct estimate about 49 mm off with a large fusion weight. The direct solver fits a common gain. A moving spatial offset and clipping break that model even if the initial displacement is good.

A **biased pilot** used the six worst old low-progress glare endpoints plus rows 8, 27, 46, 65 and 84 in the same descending zero-based ranking. Endpoint means on those eleven were 98.24 mm for the released stack, 22.82 mm for the frozen keyframe reader, 13.11 mm with a four-pixel high pass on the fine reader alone, 11.66 mm with local contrast normalization on that reader, and 11.07 mm with the same normalization on both passes. Weighting by the fraction of unsaturated neighbours was worse here (15.40 mm on both passes). The following study must also check unselected, novel and unchanged inputs.

## Frozen sampling rule

Generate five independent compound MuJoCo populations of 1,024 each, with 64 episodes per shard, using the same original [generator](../../rover_dynamics/episodes.py). Before rendering, apply the [existing physics-only rule](../../slip_recovery/screen.py) for 32 uniform control motions and 32 low-progress motions per population. Use the nominal appearance of [new_motion](../../keyframe_motion/cases.py). Also take 32 ordinary motions per block from indices 0 through 31 using [scene.draw](../../visual_motion/scene.py) on the test distribution with a separate seed.

|Use|Compound seed|Ordinary seed|
|---|---:|---:|
|Development|813101|815101|
|Calibration|813107|815107|
|Test A|813121|815121|
|Test B|813143|815143|
|Test C|813157|815157|

Development may inform the estimator, baselines beyond those below, and uncertainty design. Hold the rest closed during selection. Physics-only generation may run in advance. Commit the exact camera interventions, runtime, evaluation code and selected method **before** calibration and held evaluation. No changes based on calibration except the specified scale statistic. Use the same estimator in every condition and retain failures. Report any protocol amendments explicitly.

## Paired interventions

For each of the 288 held motions render a single nominal run, then replay the same command, gyro, launch up and image history with these seven alternatives including the reference.

* **Clean** uses the original camera bytes.
* **Glare** repeats [the old moving light](../glare.py) on new motions.
* **Sweep** varies centre, duration, extent, intensity and eye balance of a clipping light.
* **Veil** imposes spatially varying contrast compression and brightness below saturation. A clipping-only detector can miss this case.
* **Obstruction** moves a dark, textured foreground mask across ground pixels, independent of the motion.
* **Blank** delivers four consecutive scheduled full-white stereo pairs during a run.
* **Gap** removes the very same four scheduled pairs. Odd images are never substituted.

The estimator sees only the initial measured up direction, issued drive requests, gyro and optional 192 × 120 stereo from launch and even 100 ms slots. No wheel speed, poses, intervention labels, original pixels, simulator draws, hidden flags or future observations. Preserve source hashes. Distinguish no scheduled observation, an absent scheduled pair, delivered unusable images and malformed input. Invalid messages must fail closed. Score even periods without usable evidence.

## Comparisons and decision rule

Include the released stack and keyframe models on the unmodified received stream, a simple sticky switch to keyframe on observed exposure trouble, and unconditional normalization on both passes (subtract a Gaussian mean of sigma 3 px, divide by the smoothed RMS of the high pass with an 8-count floor in quadrature, multiply by 16, add 125, round and clip). Evaluate a causal alternative to protect nominal inputs and suppress moving edges. Keep model weights fixed. Development failures count as such even if discarded before lock.

Measure horizontal distance to the reference pose at each of 50 updates. Report endpoint mean, p95, worst, count above 80 mm and 200 mm, and average path error in each stratum and view. For the primary comparison on **low-progress drives**, average the four damaged image cases (glare, sweep, veil, obstruction) per motion, then form paired differences against each control. Compute percentile intervals with 4,000 paired whole-motion bootstrap draws, stratified by block. Report the individual conditions, including old glare and tail regressions. No resampling of individual frames or treating repeated optics as independent motions.

To advance to another simulation, require negative upper 95% interval endpoints against the stack, keyframe and sticky switch on the primary comparison. Also require no more than 2 mm higher mean on this comparison than unconditional normalization, no more than 2 mm higher mean on clean endpoints or paths than the stack in **each** stratum, and no increase in pooled damaged endpoint counts above 80 mm versus the stack. Report the harder comparison against unconditional normalization even when it wins. Blank and gap are separate diagnostics.

Report the released recurrent radius and the candidate's unadjusted and calibrated radii. For a single global calibration multiplier take the maximum over strata of the ceil(0.95 × 33) order statistic of each calibration motion's worst error-to-scale ratio over all seven views and all steps. Measure empirical simultaneous coverage, fraction of steps reported within 80 mm, and misses among those steps. This is an intentionally demanding check on a small sample. Include loss of availability when declining optical evidence. No safety guarantee or real-camera inference follows.

Time the full reader independently of shared measurements used in batch scoring. Use the first two drives per stratum and test block in generated order across all seven conditions, one CPU thread, both forward and reversed method order, with initialization and all observations inside the timer. Check positions against archived predictions. Report the extra cost, per-update tails, and the precise scope of uncertainty work. Timing does not set actuation deadlines. No test here authorizes steering.
