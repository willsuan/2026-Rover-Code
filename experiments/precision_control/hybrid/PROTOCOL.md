# Keep adjacent stereo and repair only a short outage

Separate, disconnected controller comparison following [development on recorded histories](SCREEN.md). The development screen had better average speed and displacement with gyro conditioning. Some individual errors and the late-loss 95th percentile grew. A new physical comparison is needed. Start that comparison only after the first two [position and velocity studies](../README.md) finish their independent repeats and audits. No evaluation road from those studies enters this one.

## Locked policies

Use the [original Incumbent](../../camera_tracking/simulate.py) at 10 Hz, the same parked survey, controller, coast interval and world generator as in the [position experiment](../PROTOCOL.md). Retain all issued commands, holdings and refusals. No wheel readings, future fixes, outage schedule, terrain labels, true motion, fitted motor constants or contact forces enter the observer. The independent 20 ms latch may inhibit requests and all new corrections permanently. No estimate can override this latch. In every departure the native camera and gyro monitor runs through 8.2 s. No new corrections after the final decision at 7.0 s. No scheduling or transport delay is modeled.

| Policy | Forward speed in a short explicit gap | Position adjustment on first return |
| --- | --- | --- |
| Hybrid | Conditioned | Refined |
| Incumbent | Native | None |
| Forecast | Conditioned | None |
| Bridge | Native | Refined |
| Lag | Identified | Refined |
| Blend | Half Identified and half Native | Refined |
| Geometric | Native | Previous guarded projected shift |
| Learned | Native | Previous projected shift with frozen learned weight |

* **Native** means the adjacent observer's own speed. Every arm uses that speed when both adjacent image pairs were received, even if the native optical method had little support. Never replace a noisy but present image with a prediction. No image at launch means no anchor. An uninterrupted or fully blind input must leave all policies identical.
* **Forecasts** use the exact [development definitions](SCREEN.md). At the first omitted exposure, require the preceding adjacent update and at least eight supported intervals in the last ten. Freeze the prior 20 completed mean requests and native velocities with initial rest padding. Use only subsequent completed requests and gyro blocks. Bound a forward change to 0.30 m/s. Keep lateral and angular rates. Integrate the change in the gyro midpoint heading. Stop after nine intervals since the last received pair or on the first return, whichever comes first. The return has no adjacent velocity measurement yet. Predictions never enter optical support counts or overwrite an earlier decision.
* **Refined** uses the two endpoint stereo images, intervening gyro rotation and the native uncorrected displacement as the registration prior. Use the existing [temporary stereo plane projection](../../visual_motion/reacquire/accelerated.py), [guarded spectral match](../../visual_motion/reacquire/features.py) and [bidirectional photometric fit](../../precision_motion/direct.py). Require the existing [reliability check](../../precision_motion/fusion.py), agreement with the spectral displacement within 35 mm, and both displacement magnitudes at most 0.145 m per elapsed block plus 80 mm. An invalid or untrusted fit contributes nothing. Rotate the measured residual from the anchor into launch axes, subtract the change already integrated by the forecast, then limit this one translation jump to 160 mm. Preserve its offset thereafter. Do not differentiate it for feedback.
* **Geometric** and **Learned** use the earlier [camera recovery implementation](../../visual_motion/reacquire/observer.py), respectively `limited` and `projected_appearance`, with the same native prior and no new learned inputs. Keep their original gains and bounds. All corrections are disabled when more than nine intervals have elapsed. The long gap here is also beyond the earlier implementation's own limit.
* After expiration preserve the last offset and resume native increments. Never relabel an old observation as a recent one. No correction is applied to held or refused requests after inhibition.

## Fixed roads and optical interventions

Draw consecutive indices starting at zero. Seeds 874003 and 874009 are reserved exclusively for two wiring checks per panel. Use indices 2 and 3 for the repeat pilot. No pilot result contributes to the comparison.

| Panel | Seed | Requests | Condition |
| --- | ---: | ---: | --- |
| Combined | 874019 | 256 | Original combined course with eight omitted exposures |
| Repeat | 874031 | 256 | Independent draw of the same test |
| Ordinary | 874043 | 96 | Independent nominal courses, no interruption |
| Restored | 874019 | 96 | Remove the combined gap |
| Braking | 874019 | 96 | Move loss to 5.8 through 6.5 s inclusive, return at 6.6 s |
| Brief | 874019 | 64 | Length 1 + index modulo 7, first omitted slot shifted by (index divided by 7, rounded down) modulo 2 |
| Stale | 874019 | 64 | Fourteen missed exposures at original onset, first receipt 1.5 s from anchor |
| Bands, soft, glare, blind | 874019 | 48 each | Same image stresses as the position comparison |
| Changed | 874019 | 48 | Modified mechanical scene and survey |
| Raised, lowered, pitch | 874019 | 16 each | Same camera mount changes as before |

Run 1,216 requests and 9,728 physical histories. Repeat every history exactly in a new process. Only 608 independent base indices are drawn. Repeated interventions share the first combined roads and cannot increase the primary denominator. The 96 braking losses are assigned by clock, regardless of measured speed. Preserve all of them.

## Locked comparisons

The primary outcome is Hybrid minus Incumbent in contact-free settled arrivals across the **512 combined requests** in table order. Use the same [physical criteria](../PROTOCOL.md), all refusals retained, and 4,000 paired whole-request percentile bootstrap draws with seed 2731. Report gains, losses, new and removed strikes per reference and per panel. Keep 2 ms force excursions separate from the 20 ms latch. Recompute each offer and forecast from completed observations. Verify that before any controller can respond to a correction, identical input histories must have the same camera pixels, requests, physical motion and contact record.

On each departing drive with a gap, compare the native estimate and the estimate used on that same physical history. Measure displacement relative to the last received camera pose before the loss, at the last missed slot and first receipt. Compare the mean absolute forward-speed errors over **missed slots only**, using physical interval displacement projected into the actual midpoint heading. Include every departure even if a latch later intervenes. Preserve inactive and unsupported clocks. For sensitivity report the 95th percentile displacement errors and the split by whether a missing exposure overlaps the final two seconds of scheduled movement. Include intervals and effects for whole requests, not individual samples.

For descriptive braking diagnostics, compare average path speed and side request during the 200 ms ending at the anchor and the 200 ms ending at receipt. Positive change denotes slowing or request reduction. Describe the subset with actual slowing in **Incumbent** separately. This is retrospective grouping on the control trajectory and cannot inform the predictor.

A result can justify another simulation only if all conditions hold.

1. The lower 95% primary bound exceeds zero and the upper bound on corrected minus native mean absolute speed error on the same Hybrid histories is below zero.
2. On pooled combined, Hybrid has no fewer arrivals and no more strikes than any control. Also require no individual added strikes versus Incumbent on any panel and no decline in arrivals on any panel versus Incumbent.
3. The overall and final-approach 95th percentile horizontal errors at the last missed slot on Hybrid histories do not exceed the corresponding native estimate on those same histories.
4. Uninterrupted and fully blind histories match Incumbent exactly. No late or unsupported use of a forecast or camera shift. All causal, physical and repeat checks pass.

Any failed criterion keeps the existing reference. Show the first combined gain, loss, added strike and removed strike versus Incumbent when present, combined before repeat. Also retain the first braking gain and loss with positive physical slowing in Incumbent and an active return in both policies. If no such braking disagreement exists, illustrate the first active slowing pair. Never infer a rate from selected illustrations. The previous studies and all controls retain their original status, regardless of these results.
