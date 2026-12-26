# Can the cameras plan a better release before lifting?

The [template experiment](../arm_futures/RESULTS.md) found that one correction estimated from the camera-derived state was competitive with a fit that also consumed jaw feedback. In a separate continuous pilot some requested offsets failed the straight-line interpolation check and fell back to an existing template. Those observations suggest two independent improvements.

- Reuse the already validated images, pose estimates and clearance evidence. Predict the desired release from the requested marker and the measured state alone. Use no assumed measurement of jaw effort, relative load pose or support force.
- When the desired command is blocked, use the geometry of forbidden release offsets to look for a closer admissible command. Compare this with the original interpolation using exactly the same measured state, correction and target.

This is a synthetic bench test. Its destination bounds, marker radius and obstacle assumptions match the [continuous study](../arm_futures/CONTINUOUS.md). It cannot authorize a grip. A real transfer requires independent measurements through pickup, transport and release, even when the predictor requires only cameras.

## Freeze the comparisons

Use a new 192 matched starts, 192 starts with shifted appearances and 72 non-targets. The seeds start at 1288100000, 1288101000 and 1288102000 respectively. Use twelve examples per group beginning at 1288120000 for software checks only. Use the same scene distributions and one independent marker sampled uniformly in area within the original 12 mm disk. Keep the supplied pre-pick readers and the previously fitted weights frozen. Never choose a command using a future outcome.

Compare the original release, nearest geometric template, continuous geometric inverse, goal-conditioned inverse network, bounded latent search and the common correction estimated from both state and actuator history. Keep all previously required placement checks. Compare four additional camera-only methods.

1. The common correction estimated from measured state alone, using the original four interpolation fractions.
2. Geometry alone with the new projected search.
3. The state-only correction with the same projected search.
4. Two optional pre-grip vetoes on method 3. Withhold if the predicted distance exceeds 5 mm, or if that distance plus the previously calibrated variable radius exceeds 5 mm. These are accuracy preferences. They cannot establish collision risk. A withheld transfer is an unsuccessful request at both tolerances.

Check the efficient path against the original measured reader on every start. Require identical grip decisions, state vectors, template banks, observed envelopes and continuous geometric choices. Require the new state-only numeric kernel to agree with the training implementation on its mean and reported radius. The short path never accesses image crops used exclusively by the neural networks or the later actuator history. Run camera-only choices before obtaining the simulated lift. The other methods receive the same measured actuator prefix as before, when available. The original release supplies that prefix. Run every distinct selected command through the simulator and compare the controller histories through departure. The independent terminal witness remains separate. A failure before departure counts for every method that attempted the grip.

## Projected search

Fix grasp, orientation and wrist axes. In local release coordinates measured obstacle points induce forbidden rectangles for the handle, shaft, head and gripper. Take their union across all three measured tool-center hypotheses. Intersect the allowed region with a 19.999 mm offset disk and a 38.999 mm hand-displacement disk. Expand the rectangles by an additional 0.02 mm on each side for numerical stability. This is a model of the existing endpoint footprint. It says nothing about unobserved solids or the swept path.

Consider the requested position, radial projections onto either disk, circle intersections and the nearest remaining point on each relevant horizontal or vertical rectangle boundary. The search retains the original straight-line result and may use an existing admitted template. Compare predicted terminal distances for all alternatives. A new candidate must independently pass the original measured clearance, hand and wrist checks for all three hypotheses. Stop after the first better admissible boundary candidate in distance order. Limit search work explicitly and use the original result if the budget is exhausted. A missing tool-center estimate cannot create a new release.

## Score every request

The primary comparison is the state-only projected search against state-only interpolation at 5 mm on matched starts. Compare all methods on held attempts, wrong-tool proposals, mechanical refusals, unintended contacts, lost grips, other failures, independently verified transfers, 5 mm hits and 10 mm hits. Preserve individual incident changes. Resample the paired starts 4,000 times and report 95% percentile intervals. Report endpoint error and uncertainty coverage only on verified transfers. Evaluate the refusal rules on their own attempted subset and on the full denominator. The previously calibrated circles came from template releases and have no guaranteed coverage here.

Measure wall and process times on 30 starts per target group with one host thread, including image preparation, grip screening, prediction and command checks. Compare the original geometric, continuous inverse and latent search paths with the lean geometric, state and projected readers. Keep waiting for the physical lift, file access, model loading, rendering and physics outside the timers. Alternate timing order and check every chosen release during measurement.

Keep replayable examples of a geometric improvement, a regression, a held task and any available physical failure. The earlier [forced low-friction intervention](../arm_futures/INTERRUPTIONS.md) remains a separate demonstration of why the independent monitor matters. It does not contribute to this new test.

### Secondary precision replication

The completed [continuous comparison](../arm_futures/CONTINUOUS.md) tied at 5 mm across all flexible methods, despite different mean errors. After seeing that tie, inspect the existing results at 1, 2, 3 and 4 mm as an exploratory analysis. Repeat those thresholds on the new, still untouched starts here. Report the inverse network against latent search, geometry and the fused correction on mean error conditional on paired verification. Use paired differences, with lower error preferred, and retain all starts for the hit counts. Keep 5 mm as the primary measure and report 10 mm as before.
