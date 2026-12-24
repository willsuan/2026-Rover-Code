# Does history identify which motion forecast to use?

The earlier adaptive model was better in one response regime, and the hybrid recurrent model was better in three [previously measured regimes](../response_study/RESULTS.md). Train a selector using **only** the past 20 bounded requests, six wheel rates and gyroscope yaw rates sampled at 100 ms intervals. Decide once for a whole family of proposed maneuvers. Keep the selected weights common through each predicted path. The selector never sees a future command, condition name or expected path, even when proposals differ.

## Independent data

Use the [flat-response generator](../response_study/drives.py) with new independent seeds and the original four paired conditions. Each source index generates the same history of desired actions and the same future plan across ordinary, delayed, slippery and combined interventions. Draw noisy sensor overlays in the same order within a split. Do not split conditions of the same index across training and evaluation.

| Use | Seed | Sensor noise seed | Histories per condition |
| --- | ---: | ---: | ---: |
| Train | 482293 | 712661 | 2,048 |
| Choose architecture and epoch | 681523 | 712663 | 512 |
| Confirm | 424541 | 712667 | 2,048 |

The four predictors remain frozen. In addition to the original predictions, symmetrize both local models by averaging each body-rate forecast with the reflected prediction for the reflected history and request. The direct and hybrid models already implement side symmetry. Combine predicted body rates with a convex mixture, then integrate the resulting twist on SE(2). Never average headings in the world frame. The features include side-symmetric statistics of the identified lag filters, excitation, rate variation, encoder scatter, turning response and gyro residuals. A stationary window has little information about friction or lag.

## Fit and choice

Fit all selectors with seed 412031 and the same 48-epoch ceiling. Use mean two-second error in metres plus 0.4 times absolute wrapped heading error in radians, with a further 0.15 weight on the mean over two seconds and 0.10 on the final error after one second at zero request. For the 48 checkpoints of each architecture keep the lowest unaugmented two-second tuning score. All standardization parameters come from the training set. Freeze the four-expert `shared` selector for the primary confirmation after the following tuning results. Rounding to hundredths of a millimetre is for comparison between runs.

| Variant | Motion weights | Selected epoch | Tuning score, mm |
| --- | --- | ---: | ---: |
| fixed | Three fitted mixtures, independent of history | 14 | 32.46 |
| linear | Three mixtures from linear logits | 21 | 31.67 |
| duo | Earlier model and hybrid only, three mixtures | 10 | 32.20 |
| shared | Four experts, one common mixture | 10 | **31.39** |
| vector | Four experts, three independent mixtures | 12 | 31.47 |

The primary contrast is **shared minus hybrid**. The second question is whether history adds value beyond a tuned fixed mix of the same four experts. Check every other variant, all raw specialists and both symmetrized local forecasts. Report all adverse results. Include a rate-only rule selecting the paired earlier forecast if the estimated mean delay plus time constant is less than 0.25 s and at least two request changes exceed 0.045 m/s. Otherwise it selects the hybrid. This simple threshold is a heuristic. No confirm labels are used to choose it.

## Confirmation

Calculate the primary score per paired request by averaging four conditions **within** an index. Use 4,000 whole-history resamples with seed 2731 and a 95% percentile interval. Include each condition, the lowest quarter by request first-difference energy and the all-zero history subgroup. Report position, heading, error after zero, distribution tails and mean expert weights. Also check sensitivity to +0.08 rad/s yaw offset and to a 100 ms shift of sensor readings only. An apparent improvement from one deterministic fit cannot estimate training variability. As a sensitivity check, fit the identical shared architecture with independent seeds 281537 and 635489 using the same training and tuning sets. Never choose among the three on the confirmation score.

Compare single-history conditioning and repeated prediction for a batch of tracking alternatives at a common horizon. Time the full input validation and motion estimation, excluding the controller's proposal generation. Rerun with warm-up and a rotation of execution order. Compare the short, two-expert, selected four-expert and uncombined baselines. These are host timings under variable load. For a deployment decision require additional independent feedback tests, observed cost on the intended computer and physical session validation. This study sends no commands.

## Tracking follow-up

Keep the forecasting decisions above fixed. Use a new seed 954557, with a separate 744629 pilot. Evaluate 256 ordinary courses, 192 with longer delay, and 256 with higher obstacles, low grip, delay and poorer optics. Reuse the [fixed-terminal success definition](../corridor_study/PROTOCOL.md). Always require the same five-frame contour mapping policy, the same scheduled route and the same contact and hold rules. Every tracking arm receives the same noisy sensor model. It experiences the motion resulting from its own closed-loop commands. Compare the previous adaptive motion estimator, the rolling hybrid, the earlier-plus-hybrid mixture and the four-way shared selector. None uses a visual correction during tracking. Measure actual positions, effort and contact from the trajectory archive.

The first question is the change in contact-free completion between shared and hybrid on the **combined** condition. Count refusals in the denominator. Include disaggregated counts of declined departures and strikes, and secondary tracking, variation and demand saturation during attempted drives. Use the same paired resampling method on whole course indices. Mean differences include identical holds. Method-specific distribution tables exclude declined drives. Across conditions, equal indices can be related. Do not sum these as independent trials. Do not use simulator execution time as onboard timing.
