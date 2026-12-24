# Can a camera-based motion history replace wheel sensors in prediction?

[Motion observer](../visual_motion/PROTOCOL.md) · [Rolling response benchmark](../response_study/PROTOCOL.md) · [Closed-loop failures](../feedback_study/RESULTS.md)

The no-encoder controller overshot even with a simulated position service. Separate the information in a velocity history from the ability to predict the next response. A world model here predicts metric body motion under an arbitrary candidate action sequence. It cannot create camera evidence, activate a controller or issue a request to a device.

## Recordings

Use the flat six-wheel [response generator](../response_study/drives.py) with a 2 s warmup, a 2 s measured history and a 2 s candidate followed by 1 s at zero. Retain the original 24,576 training histories and 2,048 development histories with seed 296741. Compare their action and target arrays to the earlier response archive. Test on **fresh** seed 583019 with 1,024 new command histories, each repeated in four conditions. Pair the ordinary response, slower response, reduced grip and both changes by drive. Each change should preserve the other random draws. Do not treat the four matches as independent samples.

Initialize attitude at rest. Use calibrated three-axis gyro samples every 20 ms with the same [measurement assumptions](../visual_motion/PROTOCOL.md) as the camera study. At 1.2 s begin rendering stereo pairs at 100 ms spacing. That gives the temporal camera gate eight motion intervals before the forecast history begins. The command observer starts at rest and keeps the entire four seconds of available causal input. Include the same mixture of texture, degraded images and explicit gaps in both training and test. Draw one optical configuration and one noise stream per paired set. No images during the proposed plan are available. Keep the simulator path and ideal wheel readings separate from camera estimates.

Only the last 20 issued side-speed pairs and 20 measured forward, lateral and angular velocity estimates reach the new predictive models. Future predictions may also use the proposed side requests through the step being predicted. Use the no-encoder estimator selected by the earlier **development** rule. Keep the camera model fixed. Ideal measurements for the older six-encoder predictor and ideal pose displacements may be used only in separately labelled comparisons. An error in these synthetic scenes does not measure the physical rover's delay, grip or stopping distance.

## Scores and transfer

At 2 s use position error in metres plus 0.4 times absolute heading error in radians. Average across the four mechanical conditions within each history. Resample paired histories 4,000 times to give 95% percentile intervals. Also report path error, final heading, the displacement accumulated during the following second at zero request, worst errors, and a per-condition breakdown. Retain the older recurrent hybrid as a separate sensor comparator. Check the causal dependence on proposed inputs and reflection across the chassis. Timing includes conditioning on history and reusing its results to evaluate multiple controls. Hardware performance remains open.

Choose models on development data. Compare a fixed response, an identified conventional response and a learned response. Use separate fresh courses to ask whether the resulting controller really arrives and settles more often with no increase in non-tire contact. Report all holds and impacts.

## Forecast comparisons

A camera velocity averages the completed interval. Fit the conventional response to that average. A 100 ms endpoint-speed filter would encode a different sensor. Use 121 hypotheses for pure delay and time constant with a positive regularized gain and a robust fit on one- and four-step changes for each side. Fit the sum and difference of translation and scaled yaw. These are body modes, with no claim that they recover actual wheel speeds. Include a single fixed response and instantaneous kinematics.

Fit (a) a recurrent residual on the identified body model, (b) a conditional linear combination of causal impulse responses and (c) the same conditional filters with a nonlinear temporal residual. Use an identical history encoder for the three and share weights across reflected commands. The filters start at the latest measured velocity and include outstanding commands. Use only past and current requests in the temporal residual, never the next proposed request. Check exact equilibrium with zero measures and zero motion pending. Compare NumPy and training implementations before evaluating.

Choose the primary learned predictor from these three by mean development score at 2 s, breaking ties by the order above. Compare it with the identified response as the primary contrast. Also report the earlier recurrent model receiving its usual noisy six-wheel signals, the same new model with camera motion replaced by command estimates, and a privileged diagnostic with exact past body motion. None of those channels enters the primary prediction. Measure the least excited quarter of test histories separately, chosen by variation in historical commands. Keep each test condition's score. Model comparisons here cannot establish field results or safety.
