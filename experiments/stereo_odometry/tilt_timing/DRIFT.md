# A second development test after the clock and history failure

[Protocol](PROTOCOL.md) · [Original alternatives](METHODS.md)

## Initial result

The timing adjustment won only on 08. Its overall improvement of 1.8% missed the 5% requirement. The clock picks different delays in each fold. A common pitch correction also failed. The short, medium and long histories all made the average worse. Preserve **Clock as the original failed selection** and retain these controls in the retrospective test.

| Method | 22 held out | 08 held out | 21 held out | Mean |
|---|---:|---:|---:|---:|
| Steady | 1.08888 | 2.02341 | 1.53120 | 1.54783 |
| Clock | 1.14439 | 1.82252 | 1.59298 | 1.51996 |
| Constant | 0.98714 | 2.16282 | 1.48687 | 1.54561 |
| Both | 1.12717 | 1.99723 | 1.57865 | 1.56768 |
| 10 s history | 1.12467 | 2.30703 | 1.82282 | 1.75151 |
| 30 s history | 1.41000 | 2.34433 | 2.42244 | 2.05892 |
| 60 s history | 1.09254 | 2.35702 | 2.42454 | 1.95803 |
| 30 s with Clock | 1.63512 | 2.21452 | 2.45673 | 2.10212 |
| 30 s with Constant | 1.58412 | 2.76667 | 2.57099 | 2.30726 |
| 30 s with Both | 1.83707 | 2.64534 | 2.58328 | 2.35523 |

The fitted camera pitch corrections are −0.07927°, −0.16258° and −0.09312° when holding out 22, 08 and 21 respectively. The full fit is −0.11207°. All use a smooth robust regression with loss `sqrt(1 + x²) − 1` for each normalized vertical chord residual. The linearized response accumulates the vertical component of the cross product of camera right and each displacement rotated to map axes. Add a penalty of 0.025 times squared pitch in degrees to the mean loss. Use ten reweighted least squares iterations. The [first calibration](calibration.py) repeated with SHA-256 `9a97b26f1217592388f62aafc069d9efd3b27ddc2f07d2cac8afa4eed5fbe56f`.

The development streams had widely varying conditions. Steady downweighted 157 of 265 used tilt readings on 22, 283 of 452 on the moving segment of 08 and 198 of 267 on 21. The last tilt reading on 21 was over 55 seconds old at the final camera exposure. On a nearly stationary part of 08 the recorded tilt changed by hundredths of a degree. During travel through 08, individual components of gravity transported to the visual frame had several degrees of scatter. These discrepancies motivate a second declared experiment at the same timestamps. No new height forecasts on 12 or 20 have been inspected.

## Additional alternatives

A camera error that accumulates slowly with travel is different from a fixed pitch and from vibration. Estimate gravity with a separate observer operating on the same camera increments and the **tilt events only**, keeping Steady as the heading source. Use Steady's unaltered tilt orientation when tilt data is missing or older than five seconds. Otherwise rotate its estimated gravity minimally toward the second observer's tilt by at most 3°. No extra pitch, lag, sun information or position measurement enters any of these alternatives.

1. **Loose** repeats the earlier angular filter with 3.2° tilt noise and a 0.018° per square root metre visual random walk. **Responsive** uses 0.05° visual noise with the same tilt setting.
2. **World** adds a world-frame drift prior of 0.02° per metre to Loose. **Tight** keeps the same bias model with the original 0.8° tilt setting.
3. **Camera** estimates a small pitch drift per metre in the camera right direction, using the instantaneous camera orientation and direct unit gravity observations. Use the Loose noise weights and a 0.02° per metre bias prior. **Stationary** uses the same filter with higher tilt precision only after sustained low visual motion.

Keep the same normalized held-section vertical loss, three sections and connected windows. Select the lowest loss of these six additional candidates. Require 5% improvement over Steady and improvement in at least two of the three sections. The first selection cannot be rescored as a success. Use the existing retrospective criteria independently for both choices, preserving every control on original directions. This follow-up is motivated by development results and shares that evidence.
