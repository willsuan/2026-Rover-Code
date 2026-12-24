# Predicting slip on a different surface

A camera can estimate where a vehicle has already gone and still fail to predict what will happen under the next request. In [the simulated example](../../tools/rover_lab/forecast.md) these problems differed by nearly a metre. This study asks a narrower question using real ground vehicles. Given the next two seconds of requested speeds, the wheel speeds at the start, and an initial turn rate, how well can we predict the next local trajectory? When does adaptation on a small amount of new data help?

This comparison is **offline**. It uses the [Northern Robotics Laboratory DRIVE data](https://github.com/norlab-ulaval/Norlab_wiki/wiki/DRIVE-datasets) and the authors' [paper](https://arxiv.org/abs/2309.10718). The motion reference comes from point-cloud registration. It includes estimation error. The commands are the wheel representation released in the tables. They do not establish when an actuator moved. The software has no access to a vehicle. An improvement here is evidence for an algorithm to test on CU recordings. It cannot calibrate the CU chassis.

## Conditions locked before fitting

| Platform | Source | Intervals | Different surface | Intervals |
|---|---|---:|---|---:|
| Clearpath Husky, wheels | Indoor tile | 133 | Snow | 201 |
| SuperDroid HD2, tracks | Indoor tile | 211 | Snow | 206 |
| Clearpath Warthog, wheels | Gravel | 120 | Ice | 197 |

Use all three nominal two-second rows in every retained six-second interval, in the order supplied. Group by three consecutive rows with the checked transition and steady masks. The last two rows have the interval index. The first sometimes carries the previous index. Test the grouping before learning. Do **not** randomly split individual rows. The command distribution and acquisition can change as well as the surface. The three vehicles do not provide independent replicates of a single surface effect.

1. For each source recording of length N set A = floor(0.70 N) and B = floor(0.85 N). Fit on [0, A), develop on [A+2, B) and test on [B+2, N). The two complete excluded intervals at each boundary separate adjacent maneuvers. Choose all settings or epochs using only the fit and development sections.
2. For each new recording reserve the first 24 intervals for adaptation. Evaluate zero, 4, 12 and 24 complete intervals of target supervision. Use nested prefixes without reordering. Leave two additional intervals out. Always score on [26, N). The final comparisons include 526 new-surface intervals and 1,578 responses. These comparisons are paired. A response in one row is not a new trial for every method.
3. The table schema, grouping, signal availability and input ranges were inspected to prepare the importer. No new-surface trajectory errors were measured in choosing a method. Report all frozen comparisons including adverse results. Do not tune on the outcome of a test split.

## Data contract

* The predictor receives only the two requested wheel channels at 20 Hz, initial left and right wheel rate, initial IMU yaw rate and platform constants. Use the first released sample as an initial measurement. Check a command-only control. The logs do not prove online latency or the causality of upstream filtering. The source [parser](https://github.com/norlab-ulaval/norlab_WMRD/blob/2d6aa5e8408667c941332144b0f9b900eba2d98c/data_utils/dataset_parser.py) describes the local coordinates and commanded rates. The [slip parser](https://github.com/norlab-ulaval/norlab_WMRD/blob/2d6aa5e8408667c941332144b0f9b900eba2d98c/data_utils/slip_dataset_parser.py) documents nominal bounds and geometry. Treat those constants as model assumptions. In particular two different Husky baselines appear in these sources.
* The transition mask, step ID, surface, later measured wheel and gyro samples, fitted powertrain fields, smoothed, interpolated and derived velocities, slip corrections and reference poses are excluded from the predictor. Require each prefix output to remain unchanged when later proposed controls change.
* Predict local x, y and heading at 40 successive nominal 50 ms ticks. Use released relative ICP coordinates 1 through 39 for the intermediate targets. The last target is the separately supplied relative endpoint. Wrap heading differences. The finite-rate reference can repeat between updates. No timestamp interpolation, global alignment, yaw correction after prediction or removal of large errors is allowed.
* Use the same request limits and zero-order-hold conventions in matched models. Include a bounded ideal differential drive, an identified lag and slip model, a nonlinear kernel correction and recurrent prediction. Explicitly compare recurrent learning with and without the physical residual. Estimate the effect of the first telemetry sample. Keep three fixed training seeds and report ensemble behavior. Never choose a seed using test outcomes.
* For the support experiments estimate a trajectory correction only from complete pairs of earlier target inputs and reference paths. Use one frozen correction rule for all methods. Show the unadapted result and the cost relative to a simpler method using the same support. Keep the source weights unchanged. This tests information from an independent supervised calibration. An onboard-only update would require a separately validated reference.

## Measures

Report planar endpoint distance in metres, absolute wrapped heading in radians, average planar error along the trajectory, p95 endpoint errors and counts. Separate the transition from steady cases. The primary scalar is the norm of planar distance and half the nominal track width times absolute heading error, divided by the nominal distance at top speed over two seconds. Average rows within an interval and average the three vehicle means with equal weight. Also show each vehicle separately. This scalar is a comparison scale, with no relationship to permissible clearance.

The primary zero-shot contrast is recurrent residual minus identified dynamics on the new surfaces. The main adaptation contrast is the change for that recurrent predictor after 24 complete intervals. Report the same adaptation for the conventional alternatives, and compare against the kernel model. Use 4,000 paired circular moving-block bootstrap draws of eight whole intervals within each vehicle, with independent draws across recordings. Give percentile intervals, data counts and the number of independent platforms. These describe variation along the recordings, not the population of all possible vehicles or surfaces. Retain all predictions for independent recomputation. Report runtime separately from accuracy.

## Frozen implementations

The source-only lag search initially ended at 0.20 s. That value won for all three vehicles. Before measuring either evaluation split, extend it through 1.00 s. Keep both the pure delay and a separate fitted exponential response time. The [training audit](lag_audit.py) distinguishes commands by whether the magnitude of the requested wheel-speed difference is at least the mean linear speed, using the bounded turn rate and nominal width. Its purpose is to expose model sensitivity. The all-command fit predicts every test row. An effective delay can absorb upstream timing errors, labeling, smoothing, errors in the response equation and slip.

| Predictor | How it works |
|---|---|
| Ideal | Convert the two bounded requests to forward and turn rates. Use the planar exponential over each held interval. |
| Identified | Fit 13 parameters for acceleration, initial state scale, nonlinear slip, cross coupling and lateral velocity. Use a robust damped Gauss–Newton fit to training poses. Select a delay by training objective. |
| Kernel | Correct that fitted path using a separate Gaussian kernel ridge regression per horizon. Select a width and penalty on the source development examples. |
| Direct | A 24-state recurrent model maps the offered commands and initial telemetry directly to body velocities. |
| Residual | The same neural architecture models a correction to the identified velocities. The gate bounds the correction as commanded and initial motion go to zero. |
| Blind | Apply the residual training recipe with the initial measurement replaced by zero throughout. This ablation still uses fixed source calibration but receives no current telemetry. |

The three recurrent fits per architecture use seeds 21737, 37171 and 72931, one vehicle at a time. Use a batch of 64, 96 epochs of AdamW and cosine rate decay. Select each epoch by the lowest normalized source development score. Average the three estimated velocities before integration. Keep all three individual scores on every evaluation split. Fit the common adaptation layer to the predicted local x and y errors and sine and cosine of the heading error. Use one Gaussian kernel per horizon with width 1.0 and ridge penalty 0.35. Its features include the bounded prefix mean, current command, initial telemetry and initial mismatch. Retain the zero-start input for the blind ablation. Even the ideal baseline gets this adaptation with telemetry for a strong comparison. Report the original uncorrected ideal result separately.

The four-epoch pilot tests numerical plumbing on the fit and development partitions only. None of its weights or scores enter the final evaluation.
