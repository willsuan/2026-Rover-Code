# Can a rover screen a menu of drives before starting?

A prediction of progress can look good while a suspension link strikes a ledge. This study asks two questions. Can a method reject paths with simulated non-tire contact? Among the remaining options, how often can it still make a useful choice?

## Frozen observation and target

Use seed 849023 in [scenarios.py](scenarios.py). Each independent group has a single two-second history at 10 Hz, one 192 × 120 synthetic disparity image and seven proposed two-second commands. Simulate all seven from the same saved state. The [mechanism](../rover_dynamics/README.md) comes from a team placeholder model with assumptions about contact shapes, mass, optics, motor response and friction. Every target is synthetic.

An event is the first 100 ms interval in which the normal force on any non-tire part exceeds 1 N at a solver evaluation or original 20 ms endpoint. Measure first-event likelihood over 20 bins with right censoring for plans with no observed event. A label cannot certify a drive's safety, body clearance, allowable force, tip resistance or ability to stop.

| Split | Scenes | Use |
| --- | ---: | --- |
| fit | 8,192 | Estimate model parameters |
| dev | 1,024 | Select epochs and logistic penalty |
| calibration | 4,096 | One grouped order statistic per method and risk level |
| test | 2,048 | Independent primary comparison |
| lag_grip | 1,024 | Change motor response and traction |
| geometry | 1,024 | Taller obstacle and an opposing second obstacle, when present |

Test and both stress splits share initial random draws for corresponding groups. Also evaluate the full test panel with the central half of the image removed, a blank frame and a clear-terrain frame substituted using the exact same starting state. Keep physics, plans and labels unchanged in these three controls. Incorrect association can present convincing, well-supported false evidence. A separate small seed 884129 is available for software tests and does not enter the reported scores.

## Models

Hold the [motion predictor](../rover_dynamics/RESULTS.md) and [paired terrain model](../terrain_forecast/RESULTS.md) fixed. Sample a 3 × 7 stencil of local heights and support around each predicted front suspension end at every 100 ms interval. Use the motion-only poses for this sample, never the observed future poses. Retain side-relative speed, twist and prior trajectory. Surface support is mandatory for the screened choices. Both sides need at least 20% sample coverage across the band from 0.82 to 1.62 m forward and the fitted plane must be available. Coverage alone does not exclude hazards in unseen regions.

1. Choose the lowest-cost plan, first without screening, then requiring only support.
2. Use the maximum across times and sides of the third-highest supported elevation in a 3 × 3 link patch. Compare with a ridge-regularized logistic model of 16 hand-designed features.
3. Train a side-shared neural model that predicts first-event probabilities over the known command horizon. Use a discrete survival likelihood and a term for any event over the horizon. Compare a blind control, the stereo model and an additional loss for ordering same-scene plans with different outcomes. The paired variant is the primary learned method. Include a three-seed average of paired models. No real-time extrapolation or hidden state from another scene.

Select epochs by individual-plan Brier loss on dev. Estimate models on fit only. Use label-free, frozen inference for the calibration and evaluation runs. Retain the simpler comparator whenever added complexity buys little at the same false admission target.

## Scene-level calibration

For each predictor separately, assign every unsupported plan the maximum score 1. In each calibration scene **with at least one event**, take the minimum risk score of the event plans. Let n be the number of such scenes and k = floor(α (n + 1)). Take the kth smallest scene score using one-based indexing. Admit a supported plan only if its score is **strictly less** than this threshold. If k is zero hold everything. Do not randomize ties. The primary α is 0.01. Report 0.05 secondarily.

This uses the [split-conformal rank argument](https://arxiv.org/abs/2107.07511). Conditional on n, a new event-positive scene's minimum is exchangeable with those n values if scenes are independent from the same population, with a fixed predictor and sampling procedure. The chance it is strictly below the kth smallest calibration minimum is at most k / (n + 1). Ties only make admission more conservative. This controls the marginal chance of **any** event plan slipping through in such a scene. Dependence among the seven plans can be arbitrary. The statement averages over calibration and a new scene. It gives no guarantee for a particular fitted threshold, conditional on driving, across methods chosen after seeing calibration, under distribution shift, after repeated replanning or on a real rover. Hardware interlocks remain independent.

## Evaluation

Keep the same paired terrain endpoint forecast for ranking every screen. Minimize final Euclidean miss distance plus 0.4 metres per radian of absolute wrapped yaw error. Use the straight 1.2 m target first. Four offset targets reuse the same seven simulated outcomes. Preserve the [tie rule](../terrain_forecast/decisions.py). No admission means hold, recorded separately from each selected outcome. An offline hold does not simulate a braking action.

Report all of the following.

* Positive scenes with any event plan admitted, numerator and denominator. Report scene counts for complete rejection and for complete rejection when an event-free plan existed.
* Lost opportunities and retained choices. On the straight goal count contacts, changes and event-free selections. Report endpoint cost and regret relative to the best event-free option where a safe comparison exists. Count useful choices within 5 cm of the best event-free cost over all scenes with at least one event-free plan.
* Report raw discrimination and calibration of probability models before thresholding, including unsupported cases. Give differences paired by scene, with calibration fixed, and do not treat the seven plans or the offset goals as independent samples.
* Report whether each method could have improved on simply holding. Diagnose shifts separately. Keep the same thresholds. Unavailable, hidden and misleading observations require separate tests.
