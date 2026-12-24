# Fixed-terminal approach study

Compare how reliably the same controller can reach a requested pose in 7.2 seconds plus one second at zero. A proposal may choose any permitted smooth adjustment to the reference trajectory, but its terminal position and heading are fixed. This is a **simulation** with an assumed six-wheel mechanism, simulated actuator dynamics, independent pose observations and a stationary terrain survey. No result authorizes driving.

## Hypothesis and selection

Measure whether a learned departure survey improves contact-free completion over the earlier controller and the best geometric survey from [the independent mapping study](../hazard_map/PROTOCOL.md). Attribute gains separately to the response predictor, extra exposures, route choice and the image model. Use seed 307673. Development used seed 161309. Seed 518021 is reserved for smaller software tests with pilot weights.

The primary condition is the combined challenge. Count the fraction of **all requests** that finish within 0.08 m and 0.08 rad of the requested pose, settle throughout the last 200 ms at at most 0.025 m/s and 0.04 rad/s, and incur neither a hold nor a simulated non-tire normal force over 1 N. Check the solver every 2 ms as well as at explicit 20 ms endpoints. A decline is a failed requested arrival. Wheel strikes, slip and stoppages can occur without a non-tire force event. Check trajectory tracking and wheel demand separately. No braking guarantee follows.

Use the [same generator](../trajectory_study/course.py) for all arms. Evaluate 256 ordinary requests, 192 with longer lag, 256 with higher obstacles, 192 with poorer camera quality and 256 with higher obstacles, lower grip, greater delay and poorer optics together. Matched indices share the requested path and action search seed across conditions. Never treat a condition, a method, a sensor frame or a time step as an independent replication of its underlying course.

## Frozen arms

| Name | Departure strategy | Motion forecast during tracking |
| --- | --- | --- |
| previous | Original reference | Previous adaptive model with height correction |
| rolling | Original reference | Hybrid rolling model |
| rolling_height | Original reference | Hybrid with refitted height correction |
| hold | Decline blocked original, no alternatives | Hybrid |
| single | Search from one-frame geometry | Hybrid |
| burst | Same search, five-frame median geometry | Hybrid |
| geometric | Same search, tuned geometric rule | Hybrid |
| learned | Same search, context network | Hybrid |
| learned_height | Same departure as learned | Hybrid with refitted height correction |

Use the learned map for the hold arm. Preserve the fixed [tracking gains and optimization settings](../trajectory_study/trials.py). Each tracking decision sees only measured history and its own target, plus the current image for visual feedback arms. A departure scan cannot be reused as a moving obstacle check. The registration fixture operates in simulator time with no simulated processing lag.

All detours use two levels of refinement, the original wheel-center footprint, 0.05 m reserve, 0.915 m/s nominal wheel budget, ten-interval taper, minimum support fraction 0.48 and clearance reward 9 up to 0.16 m. Retain a permitted original trajectory. Use the pruned native computation, checked against the full Python search separately.

The five-exposure learned rule uses the context model's continuous height estimate to identify coherent high points and its score to recover their extent. Retain 8-connected contours with score at least 0.45 and at least three predicted heights of 91 mm or greater, or every cell high for a smaller component. This planning rule is tuned for route choice on development cases, **separate** from the mapping study's standalone segmentation cutoff. The values are fixture hypotheses. The [screening study](../contact_study/RESULTS.md) also shows why contact incidence depends on geometry, commands and grip.

## Paired evidence

Count declines, reroutes, failure after starting, unsuccessful settles, strikes, pose error, path length and successful arrivals. Estimate differences in success, strikes and declines by resampling 4,000 whole matched requests per condition using seed 2731. Keep models, schedules, selection rules and calibration fixed. The first contrasts are learned versus previous and learned versus geometric. Also compare learned against the other six arms. Report observed regressions, including unnecessary declines on ordinary terrain.

The generator does not exclude conflicting terminal poses. Record a diagnostic margin between the nominal suspension ends or hub projections and any obstacle at least 82 mm high at the **requested pose**. Subtract a 25 mm link radius or 45 mm tire half-width. This simplified measurement cannot prove attainability. Never drop such cases or supply their labels to the planner. Experiments with a flexible arrival region must use a different endpoint and report.
