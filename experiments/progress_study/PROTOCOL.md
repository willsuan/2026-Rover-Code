# Early warning of lost progress

In the [fixed-terminal exercise](../corridor_study/RESULTS.md) all four incomplete departures on the learned combined arm had prolonged tire loading on a step. They spent most of the trajectory at the request limit. A non-tire impact alarm alone cannot identify these cases.

## Data and use

This experiment asks whether a passive monitor can flag an eventual large miss with at least 1.4 seconds left in the planned movement, while rarely interrupting a successful approach. Use the earlier nine-arm [fixed-goal panel](../corridor_study/PROTOCOL.md) as development data only. Keep all conditions and policies for an underlying course on the same side of each split. A repeated trajectory is not another independent example.

The independent panel uses seed 735821. The command check pilot uses 744629. Require 384 ordinary courses, 256 longer-delay courses, 384 with higher steps, 512 combined and 384 mechanically changed. Use the previous visual tracker, rolling motion tracker, burst detour and learned detour. The first two controls keep the original request. All four use the existing actuator delay, execution time, solver instrumentation and motion limits. The changed family starts from each combined draw and resamples patch width, height, length and lateral position, traction, torque and an offset 8–24 kg payload. The ordinary, lag, higher and combined generators retain all existing settings.

No new trial affects the choice of warning model or thresholds. Open the held-out outcome panel only after freezing the monitor. The unit for uncertainty is a complete course ID. Report separate conditions and policies. Never pool their counts for inference.

## Targets

Score a **large miss** if the drive departs, has no non-tire contact or hold, and finishes more than 0.25 m from the requested position. This cutoff is a diagnostic choice. Score a successful control by the original joint 0.08 m, 0.08 rad, stable, hold-free and contact-free endpoint. Keep intermediate failures and strikes as distinct outcomes. Exclude declined requests from active detection opportunities and report their count. The primary detection target is large misses on the combined condition, tracked with the rolling predictor on the original path. The combined learned planner and the shifted mechanism are explicit transfer checks.

Use at most 36 opportunities, 0 through 7.0 s at 200 ms intervals. Each can see only measured poses up to that time, previous side demands and the known reference trajectory. It receives no true velocity, plant settings, terrain, future observations, future actions, solver impacts or success labels. The event label is available only to the scorer. The observation model assumes independently measured poses. Position calculated entirely from the same slipping wheels could invalidate the method.

Count a first warning no later than 5.8 s as early. Any warning by 7.0 s on a successful drive is a false warning. Analyze contact events separately with exact simulator times. An early warning is not evidence that the system can brake before contact. Evaluate the consequences of setting subsequent demands to zero from the first warning in a separate simulator replay with the original delayed motor state.
