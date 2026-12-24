# Can occasional positions keep a stereo track on the map?

[Camera-only test](../window/PROTOCOL.md) · [Recorded orientation inputs](../aiding.py) · [Existing wheel and gyro filter](../../../ros2_ws/src/rover_replay/rover_replay/localization.py)

## What motivates the test

In the recorded Devon Island section 20, five-frame stereo adjustment reduced the final horizontal offset to 10.70 m over 290.63 m of travel. Every increment was available. Independent tilt changed that error to 10.92 m. Good local increments alone do not resolve a drifting heading. Can a slow, uneven position stream prevent this, including while the receiver falls silent?

This is a separate follow-up. Do not change the original [stereo decision](../window/DECISION.md), use a heading read from GPS or add fixes to its measurements. The paper and dataset are credited in the [stereo protocol](../window/PROTOCOL.md). Simulate the position messages from a **disjoint subset of the same sampled GPS track**. This is a replay and a controlled perturbation of reference data. The inputs and targets share survey errors and interpolation. No resulting error is a measured CU positioning accuracy or independent validation of a receiver. A common bias can remain invisible to two systems sharing a datum.

Use section 22 for development and 20 for an exploratory comparison. Both have already been examined. Reserve 12 for the final comparison and state the choice before using its outcomes. Require the underlying camera path to be intact. If it breaks, preserve the failure and report only its launch prefix. Use the same published starting orientation, zero-relative start position and causal inclinometer updates for all arms. Measure the position of the optical center. On an actual rig the antenna lever arm, time transform, initial direction, datum and frame must be measured. This module grants no actuation or arrival authority.

## Input and scoring isolation

Designate the first frame at least **15 seconds** after the start and every 15 seconds after the last designated frame as position opportunities. Stop scheduling before the last **30 seconds** to measure a final loss. Only timestamps determine the indices. Supplied messages contain the designated local and global positions at capture, measurement scale, capture time, arrival time, frame and clock identity. Set ordinary delay uniformly from 0.10 to 1.50 s. Process only messages that have arrived at the current exposure. Do not smooth past outputs. Keep local odometry unchanged. Position updates can alter the map transform only. No unmarked GPS value after the start can enter the estimator. Use exact historical capture points, or bracket the time explicitly. No extrapolation to invent a past measurement.

Split the sampled positions once. Seal presentations to the estimators, then their outputs, before comparing with the **remaining** positions. Exclude the start and all designated opportunities from all scores, including lost fixes. Preserve each duration and all positions in arrival order. Count refused anchors and report the issue of correlated samples. Simulated position noise is independent Gaussian per horizontal coordinate unless stated otherwise.

* Primary: 80 mm standard deviation plus the random delivery delay and the final outage.
* Other conditions: 350 mm standard deviation, a central 90 s outage, a 4 m horizontal outlier every fifth opportunity, and a persistent 0.60 m east offset after the first third of the drive. Keep nominal message uncertainty for the latter three. Also test capture times with an additional five seconds of transport delay every third opportunity. Reject expired updates equally. Do not give a fault label to the observer.
* Share the exact random draws, schedule and local path across methods. Use 16 seeds per condition for section 22 starting at 873787. For sections 20 and 12 use 48 each starting at 873809 and 873863. These are perturbations of one path in each section. Do not infer 48 statistically independent traverses. Use a separate seed 873733 for small checks.

## Methods and decision

Report uncorrected visual plus tilt, a last-position translation, a smoothed translation, a short robust planar alignment and a recursive position, heading and scale filter. Include rigid and scale-adjusted alignment and a heading-only correction model. The simple translation is a strong reduction of accumulated drift. It does not change the direction of future travel. Always include it, even when a larger method wins on development. Record count, median, 95th percentile, RMS, worst and terminal horizontal error and worst correction size per run. Many adjacent points overlap in time. Summarize perturbations using per-run results.

Choose one correction method on section 22 using the average over cases of the per-seed 95th percentile error, with primary, noisy and outage each weighted twice. Use mean terminal error and the stated method order for ties. Freeze the method, numeric parameters and code before opening section 12. Require a lower median of the primary per-run 95th percentile than a last-position shift on 12 and no increase in median terminal error. Also require the primary p95 advantage on section 20 for a recommendation to test on a held CU recording. Report worse cases, conditional selection and outlier handling even if the primary test passes. The tail blackout uses the last part already in the primary drive. It does not provide another route.

The decision concerns a read-only comparison for future recordings. The existing gyro/encoder estimator and its much tighter health checks remain independent.
