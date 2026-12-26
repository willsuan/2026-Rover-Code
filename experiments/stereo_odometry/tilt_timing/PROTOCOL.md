# Does a mis-timed tilt correction explain the height error?

[Previous direction faults](../direction_faults/PROTOCOL.md) · [Frozen Steady observer](../sky/estimator.py) · [Stereo-only angle correction](../distant/PROTOCOL.md)

On two previously studied recordings of the [University of Toronto Devon Island pushcart](https://asrl.utias.utoronto.ca/datasets/devon-island-rover-navigation/rover-traverse.html), a good horizontal path coexisted with a large altitude error. Credit P. T. Furgale, P. Carle, J. Enright and T. D. Barfoot, *The Devon Island Rover Navigation Dataset*, 2012. Measured tilt was frequently downweighted on both routes. Timing, vibration, calibration, acceleration, visual drift and survey error can all contribute. This test estimates an **effective offset**. A better residual cannot establish a physical clock error or a defect in the recorded sensor.

## Primary path and controls

Keep all stereo displacements at the previous [Scalar calibration](../path_fit/SELECTION.md) of 0.9944908845210132, based on sections 22, 08 and 21. Keep the original motion, exposure conditioning, direction vectors, solar model and measured launch. Do not change the previous source files, direction schedules, section boundaries or existing forecasts.

1. **Steady** is the previous unaltered observer. Preserve its output on all earlier matching cases.
2. **Clock** uses a single development-only effective tilt lag. Infer it from agreement between successive measured gravity directions after transport by short camera rotations. Fit without a position reader. Search both signs on an equal set of pairs at all delays. Account for packet arrival separately from estimated acquisition. Never consume a future camera turn or backdate an output.
3. **Constant** adds a fixed camera tilt adjustment estimated from connected vertical chords in the development recordings. A calibrated constant is a rig-specific comparison. Apply it only with measured tilt support.
4. **Both** combines the frozen clock and constant adjustment.
5. **History** tests a robust trailing average of recently measured tilt directions transported by visual rotation. Include a version without the clock and constant corrections. Keep every additional development alternative, if warranted by a failure. Preserve all original controls.

Estimate each correction using the direction observations available at the current exposure. Keep the preceding orientation for its translation. Only subsequent translations can use the new orientation. No position update, future reading, alignment of a new segment with a survey or intervention flag in an estimator. Never bridge a failed camera step. Keep invalid, absent and stale data distinct. If all angle observations are absent the corrected path must be identical to the original Steady numerical control.

## Development and selection

Use original images and direction readings only on 22, 08 and 21 to estimate lag, calibrate tilt and select the method. Use usable pieces after a break only for vertical differences. Reinitialize gravity from an available on-segment tilt sample, leave the horizontal gauge arbitrary and ignore unsupported intervals. A measured global heading is unnecessary for height differences. Use only tilt during this stage. Compute lag on short within-segment pairs of transported readings separated by 0.5, 1 or 2 seconds. Report discrepancy across candidate lags, any boundary optimum and per-section disagreement. Fit constant tilt from vertical displacement errors on 10, 25 and 50 m legs.

Hold out each whole development section in turn. Refit any lag and tilt corrections using the other two sections only. Keep the previous distance multiplier fixed across folds and methods. It already used all three development sections and is outside this validation. Compare on the same connected legs. For each length average median and p95 absolute error in estimated vertical displacement, normalized by 0.03 m plus 0.004 times leg length. Average evenly over lengths and held sections. Select the lowest-cost alternative to Steady. Require at least a 5% reduction and improvement on at least two of three held sections. If selection fails retain that candidate for a negative diagnostic. Refit on the three original sections and commit the choice, all methods, controls and diagnostics before new tilt forecasts on 12 or 20.

## Retrospective readout

Use 12 and 20 only. Both were part of earlier direction development and scale comparisons, and 20 has appeared in a separate scale and position anchoring experiment. These are retrospective tests of a change. Use all four prior image conditions on both routes. Record the original directions and retain prior delivery, missing and combined stress cases. Include a no-tilt control with sun still available and a sustained tilt bias exercise. Extra faults are artificial. Freeze their exact definitions before evaluation. Verify all forecasts before loading positions. Use the unmodified Scalar plus Steady as the primary comparison and the previous [distant camera](../distant/SELECTION.md) with the same scalar as a separate diagnostic. No adaptation on results from 12 or 20.

Report horizontal RMS and endpoint, absolute vertical RMS and p95, signed vertical endpoint, 3D RMS and endpoint, 10 m bearing and chord errors and 25 m chord tail. Keep every adverse result. For each route with unmodified direction observations require at least 15% lower vertical RMS and p95 on the recorded images and separately on the mean of the three artificial image conditions. For every image condition require no more than 0.1 m increase in either vertical metric. Require no increase greater than the larger of 0.05 m or 10% on horizontal and 3D RMS and endpoint. Allow at most 0.1° additional bearing p95, 2 mm and 10 mm increases in respective 10 and 25 m chord p95 and two percentage points lost in 10 m success. Require unchanged camera coverage and unchanged translations. Report fault cases against the paired Steady observer independently of the primary decision.

Each sequence underlies every condition and the legs overlap. Preserve measurement identities and keep images, survey positions, motion, individual direction readings and time histories private. No CU sensor availability or navigation accuracy is implied.


### Timing probe

Search effective sample times `reported time − lag` on a grid from −750 ms through +1,250 ms in 25 ms steps. Interpolate each measured turn as a constant angular rate over its stereo interval. Require both queried times inside one uninterrupted camera segment for the entire grid. Pair each reading with the first one at least 0.5, 1 or 2 seconds later, up to 0.75 s extra. Compute the angle between the transported gravity vectors in common visual axes. Average the median and 80th percentile equally, then average over delays between readings and over development sections. Choose the lowest loss and break ties toward zero. An extremum on the grid boundary requires a sensitivity report. Positive lag means the physical observation would precede its stated time. A negative lag requires holding the event until its corrected time.
