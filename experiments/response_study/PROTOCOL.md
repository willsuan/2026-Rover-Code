# Response prediction with moving histories

Use the [rolling physical simulator and model specification](README.md) with seed 296741. All conditions have flat ground. This comparison does not predict contacts or assess obstacle avoidance.

## Inputs and matching

Fit on 24,576 rolling windows, select on 2,048 independent development windows. Evaluate on 2,048 fresh command histories and proposals reused across four plant conditions. The reference, increased lag, low traction and combined conditions use the same initial mechanical draws, latent random numbers and requests. Friction and actuator response have their own streams. Reject evaluation on any nonmatching request. The response models can use only requested side speeds, six measured wheel rates and measured yaw rate through the query time, then the proposed commands. Their target includes two seconds of the plan and one second at zero.

For every input encoder add independent Gaussian error with standard deviation 0.04 rad/s plus a 0.012 rad/s offset held across the window. For the gyro use 0.01 and 0.003 rad/s. Fix the draw at seed 241541 for fitting, 241542 for development and 241543 across all four evaluation panels. Keep a separate pilot, seed 145061. No parameter choice depends on the main test data.

## Comparators

* Instantaneous no-slip differential motion and the analytic response filter mixture.
* The earlier frozen adaptive model from [the motion study](../rover_dynamics/RESULTS.md) as a transfer check.
* Refit that architecture on the new noisy rolling windows using [the original fitting procedure](../rover_dynamics/train.py). Keep reflection augmentation. Disable the old extra observation jitter. Use the original validation objective.
* Direct and physics-residual recurrent models. Both have width 48, identical initial seeds, observation error, parameter count and selection objective. Score the direct model even if the hybrid loses. Use 56 epochs and batches of 192 windows for all refitted models. The previous model retains its own representation and objective. Only the direct versus hybrid comparison isolates the use of filter information in the recurrent pair.

## Evaluation

The primary endpoint is final position error in metres plus 0.4 times absolute wrapped heading error in radians at two seconds. Compare the hybrid against the refitted previous architecture, direct recurrence and the analytic mixture. Average each method's four outcomes per command history before paired resampling. Report individual conditions separately, including the frozen earlier estimator and the instantaneous baseline. For secondary metrics report position, yaw, path error, coast endpoint and the error in additional travel after zero. Predictive fidelity after zero cannot establish a braking envelope.

Use the same 4,000 history resamples for each method, seed 2731. Report the 2.5 and 97.5 percentiles of the paired difference with all models fixed. Retain unfavorable subgroup and tail results. Include a diagnosis by the excitation in the measured request history. Define low excitation as the bottom quarter of the root mean squared first differences across both sides for each request window. Use a stable index tie break.

As a secondary perturbation, add +0.08 rad/s to every gyro input and separately delay the sensor history by one 100 ms sample, repeating the oldest measurement at the start. Leave commands and labels unchanged. Score the hybrid, direct and refitted models under these faults. Do not select parameters from these results. A closed-loop comparison requires an independent simulator study with the same bounded action and feedback interface.
