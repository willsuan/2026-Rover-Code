# Can two seconds of sensor history reveal a bad observation?

[The mobility experiment](../rover_dynamics/RESULTS.md) showed sensitivity to time shift and yaw bias, especially in difficult terrain. This follow-up uses a **new random seed** for every held-out and calibration drive. Its only output is evidence for human review. Hardware freshness checks, independent stopping logic and physical validation are separate.

## Data separation

Re-use the original synthetic fitting and development data for training, including selection of all model settings. Inputs are previous paired speed requests, six encoder rates and yaw rate in SI units. Use the full first two seconds. No plan, future reading, position, load, terrain, physics parameter, noise seed or intervention label is an input. The comparison addresses offline inspection of a full window. Any algorithm using later parts of that window cannot claim an earlier alarm.

Draw new calibration (3,072), primary test (4,096), matched reference, extra lag, lower friction, taller obstacles and combined stress (768 groups in each matched arm), seed 394627. Record a decision for every window, including motionless windows. Retain paired healthy and perturbed copies. Score their differences by independent drive. Report matched stress separately. An alert on a healthy sensor seeing genuinely different physics is a false instrument alert, even if the data are atypical.

## Faults

Construct variants from time-aligned 50 Hz recordings **before** the final sensor noise is added. Observe at 100 ms intervals. The first sample is at 100 ms, so a delay of five ticks uses the initial value from the same capture. No repeated future value is copied backward. Commands stay at their original times. The healthy observation includes Gaussian noise (0.04 rad/s per encoder, 0.01 rad/s yaw) and a fixed zero offset per sensor per history (standard deviations 0.012 and 0.003 rad/s respectively). Use identical nominal noise across variants of the same drive.

| Primary condition | Injection |
| --- | --- |
| Healthy | No fault beyond ordinary noise and offset |
| Bias | Constant signed yaw offset with magnitude uniform on 0.05–0.12 rad/s |
| Encoder | Constant signed offset of 2–4 rad/s on a random wheel |
| Late | All encoder and yaw measurements 100 ms late |
| Frozen | Hold all rates constant starting at a randomly drawn interval in the second half of the history |

Fault signs are equiprobable. One label per trial. A change in the physical operating regime is a different question from an injected instrument failure. Use a second panel on the primary test for smaller bias (0.03 rad/s), shorter delay (40 ms), delayed yaw alone (100 ms), and a reversed encoder sign. These variants are excluded from fitting. A late observation from a stationary rover may be indistinguishable from an on-time one. A reversed encoder may also be invisible at zero rate. Report moving and stationary histories separately.

## Decision

Compare a deterministic residual check and supervised alternatives. Reserve healthy calibration observations for one threshold per method. Set the nominal healthy alert budget at 1% per full history. Use the one-based rank ceil(0.99 × (3,072 + 1)) = 3,043 and alert only for larger scores. The numerical target is a research operating point, independent of actual vehicle requirements. Calibration is not a guarantee under distribution shift or on overlapping windows.

Report false alerts, sensitivity by injected fault, balanced mean sensitivity across the four primary faults and remaining unflagged forecast errors. Report both the count of retained forecasts and the mean conditional error. Use 4,000 paired bootstrap resamples by drive to compare the balanced sensitivities and healthy false-alarm rates. Do not turn scores from deliberately balanced synthetic cases into field failure probabilities. A diagnostic that accepts too little data is not useful even when the remaining average error is small.
