# How to compare action predictors on a moving platform

[Recorded motion question](PROTOCOL.md) · [Manifest of development inputs](development.csv)

The extrapolation target is horizontal displacement and heading at 20 future ticks. Training used the grass fitting recordings only. Development compares **727** windows of the three possible types of motion (changing direction, speed or neither) on a separate grass recording. All 7,732 training windows passed the time and action exclusions. Overlapping windows are highly dependent.

## Choose before testing

Measure horizontal Euclidean error in metres at the 20th observation, after the final command. Each neural method uses all three seeds. Stop each seed at the lowest development mean of its 24 epochs and average the three resulting velocity predictions before integrating. The learned contender is the method with the lowest ensemble development mean. Use alphabetical order for exact ties. Keep the same models for every comparison, including the fault cases. For counterfactual plans, report how often a substitute actually differs. For equal file weights, average the means of files with eligible windows. Bootstrap whole participating files, sampled uniformly with replacement. Compute the primary window-weighted mean with the sampled window counts each time.

## Non-neural references

- Hold the recent motion constant or integrate the command instantaneously. These controls do not model skid.
- Fit separate delays and persistence for forward, lateral and angular rates. Search integer delays 0 to 9 and eight retention factors. Fit an initial-rate term and a filtered equilibrium response for each choice. Use a ridge penalty and one robust reweighting on fitting velocities only. Retain the lowest robust loss per component. The linear arm uses only the requested speed and steering. The saturated arm includes direction-preserving speed limits, requested turning effort and interactions. The effective coefficients absorb sensor timing and frame effects. They do not identify a physical transport delay.
- In two controls add one half or all of the bounded recent difference from equilibrium while an unchanged request persists. A third uses an 11-tap finite impulse response from the command history alone. A fourth averages the latter's rates with the saturated reader. Choose the strongest of **all eight** by exactly the same development rule.

## Learned predictors

All six designs share a 32-unit gated recurrent unit and a sensor encoder receiving two successive five-interval blocks. The input is the last second of body increments in each preceding interval's local frame, angular readings and requested controls. A time step also receives the present and two past proposed commands. Delays crossing the launch boundary read historical commands. The output is a velocity, integrated in the frame at the beginning of the step. No pose alignment follows inference. All proposals have the same 20-step horizon, and a prefix test verifies that changing a later request cannot alter an earlier prediction.

Direct prediction omits both model outputs. The other readers take the saturation and finite impulse responses as additional features and correct the saturation model's velocities. The inertial design excludes odometry, uses the impulse response for both priors, and retains the angular sensor. This compares different information and a matching baseline. That channel removal is deliberate. An unflagged failure of the ordinary sensor is a separate intervention.

The base physical loss combines trajectory and final displacement with wrapped heading and robust velocity supervision. Three additional arms predict four latent vectors from the corresponding recurrent states. A detached encoder of future measured motion and angular rates supplies the targets, updated with a 0.99 exponential moving average. The first adds no dispersion penalty. The second uses the variance and covariance penalty from the simulation study. The third uses [its one-sided supply adjustment](../action_latents/capacity.py) following the [SADL research](https://arxiv.org/abs/2611.21596). Dispersion uses one observed history block per example at each step. Batches can contain overlapping trajectories. This is a task-specific test of those ideas. No pretrained representations or paper model weights enter this comparison.

Use seeds 722801, 725044 and 740811. Feed the same permutation on a given seed and epoch regardless of random draws inside the loss. AdamW, learning rate 0.0022 decaying to 0.00022, weight decay 0.001, batches up to 192 and gradient clipping to unit norm. Require the whole numerical record to repeat on the same CPU and installation. A short development pilot is ineligible. The eligible comparison of predictive embedding versus physical supervision uses the one-sided arm. Report the remaining arms too.
