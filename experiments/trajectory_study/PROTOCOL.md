# Closed-loop tracking panel

This study asks whether improving two-second forecasts actually improves a sequence of steering decisions. All comparison methods see the same noisy pose measurement model, actuator family, trajectory request, sensor simulation and cost function where applicable. [The controller](planner.py) has no access to the scene generator. [The harness](simulate.py) can observe contact, the true pose and instantaneous tilt but passes only the designated observations to the controller.

## Selection before test

Use seed 54713 and the development stream only. The first 24 development courses compared six proportional feedback settings, the candidate sampling spread, trajectory penalties and a second solver. The next 24 compared heading weights and model substitutions. All remain outside evaluation. Each course was rerun separately per setting.

* Feedback gains are 2.0 longitudinal, 5.0 lateral, 2.6 heading, 2.05 m effective track and 0.20 s lead. These are empirical parameters for this fixture. The effective track captures skid when turning.
* Evaluate 24 candidates per round, two rounds, over two seconds. The controller can change its first two 100 ms requests every 200 ms. Limit each requested side speed to 0.95 m/s.
* Use weights of 1 for longitudinal squared error, 2.6 for lateral and 0.45 for yaw. Use mean sample cost plus 0.9 times the final sample cost. Add 0.02 times the sum of squared side request changes including the discontinuity from the last observation. In these formulas use metres, radians and m/s. The numerical weights express a research preference.
* Use damped least squares unless indicated. Set damping to 0.018 and central-difference step to 0.045 m/s. Bound the maximum step in common and half-difference velocity to 0.12 and 0.18 m/s by scaling both together. The sampling alternative uses standard deviations 0.06 and 0.09 m/s and five elite candidates.
* Select the ordinary steering weights for all methods. Increasing the yaw weight on the second development set lowered mean heading error but gave slightly higher average and terminal position error. With the chosen weights, the simple identified filter reached 3.92 cm mean position error and the paired stereo model 3.97 cm on those 24 courses. Hold both for independent evaluation.

## Arms

| Arm | Action search | Prediction |
| --- | --- | --- |
| feedback | None | Proportional tracking plus command lead |
| kinematic | Least squares | No slip at nominal track |
| identified | Least squares | Population filter with local response estimation |
| adaptive | Least squares | Learned identification and nonlinear correction |
| height | Least squares | Adaptive plus linear terrain preview |
| ordinary | Least squares | Adaptive plus recurrent preview |
| paired | Least squares | Recurrent preview trained with paired loss |
| sampling | Cross-entropy | Same adaptive motion model, different search |

The main camera question is paired versus adaptive. Require an improvement over identified and height to justify the more expensive learned correction. Compare adaptive with identified to check local identification, and adaptive with sampling to check the optimization method. Always include feedback. The number of forecasts is shared across search methods. The number of vectorized calls differs.

## Endpoints and stress

Evaluate 384 new test courses. Match the first 128 test identities under extra actuator delay, higher obstacles, impaired stereo, and the combination of all three plus lower grip. Course geometry, random sensor draws for wheel and pose measurements, and candidate seeds are paired by course. The poor-view intervention uses degraded optical measurements and four consecutive missing disparity frames, starting at a random decision. Non-camera strategies receive no disparity input. Requiring identical non-camera traces across the normal and poor-view pairing is an independent isolation test.

Primary endpoints are mean Euclidean tracking error across 410 measured post-command poses and the [joint success fraction](README.md#comparators). Include terminal and worst errors, heading, holds, contact, settling and command variation. Sum absolute changes separately on each side from an initial zero and average the two sums. Compute the peak absolute change of either side. Keep every trajectory after a stop. Failed approaches cannot disappear from averages. Resample the 384 independent course identities (or 128 for a stress) 4,000 times for paired percentile intervals. Show each stress separately. These intervals describe this procedure on these simulation distributions.

More accurate prediction does not guarantee more accurate control. Kinematic and response models are amenable to local differentiation. An observation near a support boundary may make the camera model less smooth. An unsuccessful comparison is evidence to retain a simpler approach. These trials isolate tracking under an assumed pose provider. Neither the forecast time nor a low position error qualifies hardware or collision avoidance.
