# Can invented camera targets improve a physical decision?

An additional simulation-only experiment, fixed before scoring the reserved panels in the [navigation comparison](../PROTOCOL.md). Keep the original comparisons and selection unchanged, including negative results.

## One variable at a time

Reuse each of three seeds from the compact SADL-style network. Keep the exact optimizer, initialization, order, update count, training partition, development criterion and network. Reuse the three existing unmodified fits. For each additional fit, independently reflect whole training starts with probability 1/2. Use the same reflection schedule across methods within a seed. The proposal array stays in its supplied order. Swap left and right wheel triples, commands, gyro sign, side-relative stencil records, map rows, and camera columns together. Reflect lateral and yaw coordinates. Retain cumulative rolling error, tilt magnitude, timing and strike. Transform the already computed priors and confidences consistently, without rerunning their estimators. This approximates a mirror of the sensor evidence, including a left camera which would move to the right in a truly reflected rig. It does not generate more independent trials.

Compare six additions to the original fits.

| Name | Detached visual targets at the four future instants |
| --- | --- |
| mirror | Original simulator RGB |
| noise | Simulator RGB plus independent Gaussian noise with standard deviation 15 RGB units, spatial noise shared across siblings |
| mean | The learned conditional mean |
| flow | A draw from the selected eight-step conditional rectified flow |
| shifted | The same flow draw from a different steering request, cyclic shift by three within a start |
| joint | A draw from the learned spatially correlated model with local scales |

Except for mirror, switch between the original and the variant **once per start per epoch** with probability 1/2. Apply the switch before the optional mirror. Use the same switch and draw indices across methods. Precompute two fixed stochastic clips per fitting start using shared noise across actions. Clip and round synthesized RGB to the same 8-bit format as the target camera. Never alter future rates in response to a new image. The shifted control deliberately breaks image/action consistency. The aim is to test the contribution of visual information under identical nonvisual supervision. No synthetic target or generator output enters the predictor, terrain screen or operational camera stream at inference. Do not revisit development augmentation or search for an advantageous draw.

The [image models](../imagine/README.md) were fitted on the same synthetic fit data. Their development records select the solver and scale model. They can have memorized features of these training scenes. The new navigation fits do not receive an additional measured observation or a physical label from those models. No held start or held render supplies training data.

## Evaluation

In each arm average three predictions at inference exactly as in the original ensemble. Report per-seed development results as well. Freeze identities of all models, draws, recipes and original selection against digests before calibration. The original ensemble is the no-augmentation reference. Test **flow versus mirror** as the primary incremental comparison. Compare mirror with the original ensemble and flow with noise, shifted, mean and joint as diagnostics. Report the paired change in position error and Brier loss, and the change in primary useful, terminal, strike and hold rates. For usefulness apply the original strict 1% height and model thresholds, fit separately on the same calibration starts for each arm. Use endpoint ranking. Resample whole starts together 4,000 times. Require a strictly positive lower 95% percentile bound on useful choices, no additional selected strikes and no additional holds to support an operational improvement. A nicer looking sample, improved retrieval or small error change on its own is insufficient.

Keep thresholds fixed on the two separate fixture changes, missing image columns, complete image loss, substituted camera and biased gyro. Do not feed missing wheels to a full-sensor model. All these are exploratory checks. The original no-wheel system is a separate fallback. Retain the independent support and geometric vetoes and count all holds. The strict claim is limited to the simulated two-second local goal. No model here has hardware authority.
