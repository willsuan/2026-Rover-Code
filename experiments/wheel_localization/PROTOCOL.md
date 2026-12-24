# Short-range local motion with uncertain feedback

The [earlier tracker](../trajectory_study/simulate.py) received a new independently perturbed version of true pose at every 200 ms decision. Test what is lost without those updates. This is a study of an information gap. The [drive README](../../ros2_ws/src/drive/README.md) lists encoder feedback as unfinished. A request or a repeated PWM value cannot fill a missing tachometer channel.

## Contract

Use the simulated six-wheel mechanism, signed side requests in m/s and a calibrated planar yaw-rate reading in rad/s. Body axes are forward, left, up. Measure incremental motion in the initial horizontal body frame. Rate measurements at both ends of a 20 ms interval are averaged. Report accumulated wheel travel and yaw every five intervals. The observer sees only the completed block's mean requests, measured rates, a fixed sensor configuration and its past state. It has no planned route, future requests, poses, load, pitch, true translation, true wheel slip, terrain, actuator parameters, trial identifier or failure signal. Integrate yaw directly, without correcting it from position labels.

Simulate independent zero-mean reading noise of 0.04 rad/s per encoder and 0.01 rad/s on yaw rate. Add one persistent bias per channel and drive with standard deviations of 0.012 and 0.003 rad/s respectively. Estimate each offset with a separate 2 s stationary reading of 100 samples. This assumes actual rest and horizontal yaw-rate compensation under tilt. A raw IMU z gyro alone need not meet the latter requirement. Do not use the instantaneous true pose to correct an estimate after departure.

| Feedback | Translation input in addition to issued requests | Yaw |
|---|---|---|
| none | No wheel readings. Compare with a delayed first-order command response. | Independent rate |
| rear | Left and right rear wheel | Independent rate |
| four | Left and right front and rear wheels | Independent rate |
| six | Each of the six wheels | Independent rate |

These are hypothetical measurement locations, including the four-channel case. A shared motor request is different from an independent front and middle measurement. The simple translation baseline averages available wheel speeds with nominal radius 0.14 m and assumes no lateral motion. Also test the median after removing the nominal yaw contribution at a 0.93 m track. Compare a calibrated ridge regression, an instantaneous nonlinear version and a residual temporal model. Require reflection symmetry by evaluating both the measured and left-right reflected evidence. Turn and lateral motion change sign. Train on local motion and accumulated position. Do not drop difficult motions or impacts to get a better mean.

## Fit and evaluate

Use only the [mobility corpus](../rover_dynamics/README.md) seed 83771 fit (32,768) for the ordinary model. For a second temporal model, an instantaneous model and ridge, add a separate seed 563883 with 2,048 matched approaches under each of the five stress settings. Keep the last 256 groups for development. Preserve matched group IDs across settings. Use the 2,048 ordinary development drives for model selection along with these development groups. The model sees a balanced choice of feedback configurations. Train with fixed seeds and select epochs by the average of ordinary and stress development errors, with equal weight for each configuration. Keep configuration choice, data and weights fixed before testing.

Report 5 s position and heading drift separately on the ordinary test panel (4,096) and each condition (1,024). Reuse of older evaluation trajectories is useful for comparison. The labels were previously examined for other tasks. For the primary position comparison use new drives, seed 831557, in the same five matched conditions and independent ordinary test. Use 1,024 per condition and 2,048 ordinary. Primary contrast is mixed temporal versus average with six wheel readings under combined stress. Report mean change and the 95% paired percentile interval from 4,000 bootstrap resamples of whole drives. Include median, p95, worst case, path error, angle and drift above 8 cm, and compare the other arms without selecting a better-looking winner from test results. Movement before the nominal 2 s forecast window is part of the score. This is a five-second odometry task.

## Intended follow-up

Test the frozen estimator in a new feedback loop. Replacing pose measurements can change future actions, so errors on recorded commands cannot by themselves establish route performance. Separate the effects of gyro quality, encoder availability, traction, current measurements and independent camera updates. Retain failed drives and separately count declined requests. Maintain a passive interface. No estimate authorizes a physical drive, independently certifies rest, or provides independent evidence for a progress alarm based on the same wheels.
