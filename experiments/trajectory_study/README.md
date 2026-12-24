# Does a better forecast improve closed-loop tracking?

The [motion](../rover_dynamics/README.md) and [stereo](../terrain_forecast/README.md) comparisons hold future actions fixed. A controller changes its own future data. This experiment checks whether a forecast helps when only the first 200 ms of each plan are applied, the simulated rover moves, and a new observation changes the next plan.

## Information boundary

[The course generator](course.py) gives the [simulation harness](simulate.py) the physical plant, noise draws and evaluator. The harness uses the same 16-degree-of-freedom articulated contact fixture as the mobility experiment. No radio, device, middleware or real actuator is involved.

[Controller inputs](route.py) are the last 20 paired requests, six encoder rates and a yaw rate at 100 ms spacing, local path targets based on a noisy current pose measurement, and optionally one disparity frame. No obstacle parameters, contact labels, future sensors, world geometry or evaluation scores enter the optimization. An external pose measurement is deliberately assumed. This isolates the local tracking problem and does not test localization, delay in the pose pipeline or a full navigation stack.

Each simulated course starts with a 1.2 s settle followed by two seconds at zero demand for actual sensor history. The simulator takes 2 ms steps. Measurements are read at the end of each fifth 20 ms tick. Every proposal holds each side speed for 100 ms. Each 200 ms decision evaluates two seconds of actions and applies only the first pair of 100 ms samples. Never substitute the prediction for the next measured pose. Terrain updates come from the newly simulated camera location.

The reference travels 2.70–3.15 m in 7.2 s with a smooth speed profile. It may change lanes by up to 0.43 m and bend up to 0.165 m away from that lane change. The last second at zero demand is retained. The [planner](planner.py) uses the complete reference in the local frame. Following a known reference is different from identifying a destination, proving an obstacle is passable or finding a global route.

## Comparators

* The feedback arm uses reference velocity and yaw rate with command lead plus measured longitudinal, lateral and heading error. Turn compensation uses an effective track parameter to accommodate skid.
* The search arms share the same starting plan, limits and measured history. They differ by prediction model. Kinematics assume no slip. The identified filter fits recent readings. Adaptive adds learned response identification and a nonlinear correction. The camera variants add the linear or neural wheel-track correction.
* The cross-entropy method samples smooth corrections to common and differential speed at five knots. It includes the feedback plan and the previous shifted plan. Refit from the lowest-cost proposals before sampling again. Evaluate the actual limited plan for tracking, terminal and control-change costs.

All speed limits, weights and stopping thresholds here are research settings. Patches are traversable test fixtures by design, with no assumption that an encountered obstacle is safe. Missing stereo keeps the motion prior. The simulated harness independently latches zero demand after a sampled non-tire contact above 1 N or tilt above 0.35 rad. It records the failure and keeps scoring every subsequent tick. This post-contact rule would be inadequate on physical hardware.

**Interpretation.** Position and heading are measured at all 410 post-command samples including the settling interval. A synthetic success requires no latched stop, final position within 8 cm and yaw within 0.08 rad. Each of the last ten samples must have planar speed at most 0.025 m/s and absolute turn rate at most 0.04 rad/s. These engineering thresholds are chosen for this study. They are independent of competition acceptance and hardware safety review.

## Local optimization

The optional damped least-squares search uses the same tracking objective and starting plan as sampling. It optimizes ten local variables, one common and one differential speed correction at each of five knots. Each round evaluates a central forecast and 20 two-sided probes in one batch. The resulting finite differences approximate the Jacobian of time-weighted tracking and control-change residuals. Solve a damped normal system, limit the update by the allowed search radius and evaluate three alternatives along the proposed direction. Reserve one first-round alternative for the original feedback request.

Keep the lowest actual forecast cost among all evaluated options, including probes. Repeat around that candidate. Both search methods can use 48 forecasts per decision. Their numbers of calls differ because the local update requires a second batch. The finite differences query the predictor only. The actual plant advances only after selection. A discontinuity in projected terrain or saturation can make the local approximation inaccurate. There is no assertion of global optimality.

## Reproduce the panel

Use the [fixed mobility study](../rover_dynamics/PROTOCOL.md), the [fixed terrain study](../terrain_forecast/PROTOCOL.md) and the [C++ stereo build](../../tools/stereo_preview/README.md). Include both Python source roots for the camera, the experiments directory and the native extension in `PYTHONPATH`. Export the linear correction with `python -m terrain_forecast.observer run/preview run/wheels/height` once if needed. The trial harness does not need PyTorch or a display.

```sh
export VECLIB_MAXIMUM_THREADS=1 OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 MKL_NUM_THREADS=1
python -m pytest -q experiments/trajectory_study
for split in test lag higher poor_view combined
do
  python -m trajectory_study.trials run/mobility/adaptive run/wheels run/courses "$split" --native
done
```

Read the [frozen comparison](PROTOCOL.md) for the sample counts and choices. Each simulation records every requested wheel speed pair and true planar pose. The per-run digest also covers all mechanical states and selected forecasts. Interrupted trials resume from complete blocks in the same directory. Change the settings only in a new directory. Append `--verify` to recompute the physical runs and compare the archived commands, paths, digests and summary bytes. The same build, CPU settings, packages and input models are necessary for a bitwise comparison. Omit `--native` to make a separate NumPy run. Small numerical differences between implementations can propagate through feedback.

The saved addresses are local files. Nothing invokes a device, opens a network port or issues a request to a vehicle.

[Independent aggregation](aggregate.py) recomputes position, heading and command-change metrics from the saved numerical trajectories, checks the hold latch, verifies the 100 ms action cadence and audits which courses are matched. The binary contact and velocity records are checked by full physical replay. The camera-only shift must preserve the complete non-camera records.

```sh
python -m trajectory_study.aggregate run/courses run/aggregate.json
python -m trajectory_study.aggregate run/courses run/aggregate.json --verify
```

Use the same environment and complete trial folders. The summary reports paired differences as first method minus second. Negative errors favor the first and positive success differences favor the first. Every stopped course remains in the calculation.

[Results on 7,168 closed-loop trials](RESULTS.md) separate the gain from terrain information, the smaller incremental effect of recurrent models and the failures on taller obstacles.
