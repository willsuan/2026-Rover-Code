# Can a recent speed estimate help while stereo is absent?

This development screen follows inspection of the first position study. The 5 Hz reader regained support one observation before the 10 Hz native observers, but had larger average displacement error at the last missed slot. Returning imagery and estimating motion while imagery is missing are different problems.

Use the Incumbent histories from all 256 combined requests in the [first comparison](../PROTOCOL.md). Keep the original motion, camera and issued requests fixed. This post hoc screen selects a hypothesis. It cannot measure a change in arrivals or validate steering. The physical samples enter only evaluation. The other policies and all later evaluation roads stay out of selection.

## What would have been observable

At a first missed exposure retain the 20 completed request and motion blocks preceding the loss, padded with initial rest as in [the controller](../../camera_tracking/policy.py). Require a supported last adjacent pair and support on at least eight of the preceding ten blocks. Forecast forward speed at most nine times. Each forecast consumes the next **completed** mean request and measured gyro turn rate, plus the native no-image forward prior. Never consume a later request or the duration of the outage. Keep the native lateral estimate and measured angular rate. Limit every forward-speed change relative to the native prior to 0.30 m/s. Insufficient support leaves that prior unchanged.

| Name | Prediction |
| --- | --- |
| Native | Unchanged no-image prior |
| Constant | Last pre-gap speed, a deliberately simple control |
| Fixed | The existing [fixed lag model](../../visual_response/response.py) started at the last observed velocity |
| Identified | The same 121-hypothesis response bank used in the controller, fitted once to the pre-gap history and then frozen |
| Blend | Equal average of Identified and Native, before clipping |
| Conditioned | Condition the forward-speed mean on all angular rates received since loss using the lag bank's covariance |

For Conditioned, let the independent left and right mode trajectories have weighted covariances L and R under their fitted discrete hypotheses. The forward mode is half their sum, the angular mode half their difference (right minus left), in m/s. Its observed value is the gyro yaw rate times the existing effective half-width. A moment-matched Gaussian update uses cross-covariance (R − L)/4 and angular covariance (R + L)/4. Add independent angular noise with 0.06 m/s standard deviation, the robust residual cutoff in the existing delay fit. Clip each angular innovation at three marginal standard deviations. Only use the prefix through the current tick. Never revise an earlier output.

## Accounting and selection

Score displacement from the last received image through the **eight** missed slots. Report final and time-average horizontal error, final 95th percentile across drives, and absolute forward-speed error averaged per drive. Also show the ninth slot separately. An adjacent-frame optical estimate is still unavailable on the first returned exposure. Split the results by the same [final-approach clock](../RETURNS.md). Report all departures, even if inhibited later. Count preflight refusals and unsupported anchors separately. For a hold before or during the outage, preserve the original physical history and use the native update from the hold onward. Such retrospective motion measurements cannot affect inhibited plans.

Choose the smallest mean last-missing horizontal error among the alternatives that also reduce the overall mean horizontal error across missed slots, the mean forward-speed error and the overall 95th percentile last-missing error, with no increase in either clock group's mean last-missing error, all against Native. Break exact ties by table order. If none qualify, keep Native through the missing slots. Report every method and the extent of fallback. No arrival inference or significance test on these reused development roads. Any controller comparison requires its own fixed protocol and new physical histories.
