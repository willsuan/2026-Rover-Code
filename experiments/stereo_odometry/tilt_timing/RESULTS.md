# The clock did not explain the altitude error

**Keep the earlier Scalar camera plus Steady as the measured-direction reference.** A development-only timing correction made little difference to the 5.822 m spatial endpoint on recorded section 12. It made section 20 worse. A 30 s gravity history cut the 12 endpoint to 0.885 m and improved all eight spatial endpoints with unaltered directions, but it had failed the development comparison and was sensitive to persistent bias. It warrants independent study.

[Method](README.md) · [Decision protocol](PROTOCOL.md) · [Gravity fits](DRIFT.md) · [Selection](SELECTION.md) · [All 1,632 rows](comparisons.csv)

Both sections are previously studied [Devon Island pushcart recordings](https://asrl.utias.utoronto.ca/datasets/devon-island-rover-navigation/rover-traverse.html). The estimates share a measured launch and the same distance multiplier. Only direction updates change in the first comparison. Both held sections informed earlier Steady development. Section 20 also appeared in a [position and scale study](../anchors/RESULTS.md). We fitted the current pitch and clock adjustments on 22, 08 and 21 only. These results are retrospective.

## What changed on the recorded images and directions?

Each horizontal pair gives RMS and final error. Each vertical pair gives RMS and p95 absolute error. The signed vertical endpoint is positive when the estimate finished too high. All numbers are metres.

| Section | Observer | Horizontal RMS / end | Vertical RMS / p95 | Vertical end | 3D end |
|---|---|---:|---:|---:|---:|
| 12 | Steady | 0.542 / 0.810 | 2.667 / 5.162 | +5.765 | 5.822 |
| 12 | Clock | 0.572 / 0.906 | 2.592 / 5.121 | +5.743 | 5.814 |
| 12 | Constant | 0.555 / 0.847 | 2.055 / 4.129 | +4.679 | 4.755 |
| 12 | Both | 0.586 / 0.944 | 1.980 / 4.088 | +4.657 | 4.752 |
| 12 | History | 0.567 / 0.883 | 0.375 / 0.625 | −0.057 | 0.885 |
| 12 | Responsive | 0.554 / 0.839 | 0.948 / 2.023 | +2.269 | 2.420 |
| 20 | Steady | 0.816 / 1.578 | 0.110 / 0.243 | −0.016 | 1.578 |
| 20 | Clock | 0.903 / 1.681 | 0.383 / 0.707 | −0.680 | 1.814 |
| 20 | Constant | 0.819 / 1.580 | 0.367 / 0.614 | −0.582 | 1.684 |
| 20 | Both | 0.906 / 1.683 | 0.726 / 1.270 | −1.246 | 2.094 |
| 20 | History | 0.792 / 1.536 | 0.165 / 0.321 | −0.141 | 1.543 |
| 20 | Responsive | 0.797 / 1.546 | 0.109 / 0.224 | −0.034 | 1.546 |

Clock uses a lag of +1,050 ms and Constant a fixed camera pitch of −0.11207°. Combining both effects helped 12 and introduced a large negative height bias on 20. The effective timing scan reduced disagreement by only 1.2% on development, and the individual optima even disagreed on the sign. The test provides weak evidence for a common sensor delay.

**Neither selection passed.** Clock reduced the normalized vertical-leg loss from 1.548 to 1.520 in development and won one section. Responsive had loss 1.656. Clock failed the retrospective criteria on both sections. Responsive passed the retrospective criteria on 12 with Scalar, and missed the required vertical improvements on 20. Both alternatives failed the retrospective checks with the distant-bearing camera.

## The effect of a trailing gravity estimate

History is the original 30 s average of robustly weighted gravity readings transported by the observed camera turns, with no additional pitch or time correction. It increased the local vertical-leg loss to 2.059 on development. The favorable endpoint score here uses a different measure and different recordings.

The table shows the arithmetic mean of the eight **spatial endpoint errors in metres** with the Scalar camera. Each count gives the number of improved endpoints relative to Steady. Every row uses the same two physical recordings with four image conditions each.

| Measured or altered directions | Steady | History | Improved | Responsive | Improved |
|---|---:|---:|---:|---:|---:|
| Recorded | 3.869 | 1.909 | 8/8 | 2.340 | 8/8 |
| Delayed packets | 5.393 | 3.218 | 4/8 | 3.501 | 8/8 |
| Latency, partial outage and vibration | 5.703 | 3.560 | 5/8 | 3.815 | 5/8 |
| +1° persistent pitch bias | 3.277 | 4.209 | 1/8 | 3.091 | 2/8 |
| −1° persistent pitch bias | 5.577 | 3.851 | 4/8 | 4.645 | 4/8 |

History improved vertical RMS in six of eight recorded-direction comparisons. On 20 under veil it increased vertical p95 from 0.233 to 0.386 m despite a lower 3D endpoint. The positive bias raised History's spatial endpoint error in seven of eight cases. The mean can mask frequent regressions. Neither the recorded route errors nor the imposed faults establish the true frequency of these conditions.

Clock corrected the visual orientation assigned to tilt, without bringing back expired packets. Of 679 tilt readings on 12 under delayed delivery, one arrived after the last exposure, 252 were stale and 426 remained available to Clock. The injected delays test delivery order separately from any timing offset of the actual instrument.

## A better camera can make a combined estimate worse

In a second diagnostic we kept Steady fixed and fed it the [independent distant-camera estimate](../distant/RESULTS.md) with the same distance multiplier. All numbers below are **horizontal RMS / spatial endpoint in metres**, using original directions.

| Section | Images | Scalar + Steady | Distant + Steady |
|---|---|---:|---:|
| 12 | Recorded | 0.542 / 5.822 | 5.001 / 9.725 |
| 12 | Glare | 1.252 / 4.203 | 0.851 / 0.610 |
| 12 | Unequal | 1.515 / 5.338 | 0.758 / 0.898 |
| 12 | Veil | 2.140 / 10.323 | 0.801 / 3.209 |
| 20 | Recorded | 0.816 / 1.578 | 1.912 / 3.330 |
| 20 | Glare | 0.649 / 1.317 | 1.217 / 2.400 |
| 20 | Unequal | 0.410 / 0.927 | 1.298 / 2.450 |
| 20 | Veil | 0.736 / 1.443 | 1.729 / 3.154 |

The sign of the recorded 12 altitude error reversed, +5.765 to −5.511 m. With both angle streams removed, the distant camera alone reduced its 3D endpoint from 56.790 to 4.885 m. With just the sun available it reduced the endpoint from 41.076 to 4.488 m. With just tilt it reduced it from 42.623 to 6.975 m. Across **all eight image comparisons** the distant camera improved the 3D endpoint whenever either sensor was completely absent. With both measured directions present, it improved just three.

This interaction is compatible with partially cancelling biases. It cannot identify the source. Calibration, timing, estimator gain and correlated vision errors remain possible explanations. Keep the camera-only comparison and the direction-aided comparison separate. This experiment did not test a switch during a drive, a new site, an independent rig or CU hardware.

## Verification and latency

There were 192 combinations of image stream, section, camera and delivered sensor history. Ordered forecasts were checked before opening the survey. For 72 Scalar controls the incoming measurements, prior camera and Steady trajectory reproduced the earlier direction experiment exactly. All sixteen methods matched Steady with sun alone and with no directions. In the latter case the orientation round trip also matched the independent calculation. All 1,632 results include the complete 2,765 or 1,442 intervals for their section.

Each timing order covers 16,828 steps per method on the original images, two cameras and recorded and combined direction scenarios. Timing starts at the direction observer, including its initial setup in the first step. Image preparation, camera estimation, packet scheduling, trajectory integration and scoring are excluded. Single-worker times come from a shared arm64 machine. Timed output must reproduce each corresponding archived path and diagnostic.

| Reader | First median / p95 µs | Reverse median / p95 µs |
|---|---:|---:|
| Steady | 50.0 / 181.6 | 49.6 / 159.7 |
| Clock | 49.9 / 193.9 | 49.2 / 173.4 |
| Constant | 51.6 / 172.1 | 51.2 / 157.6 |
| Both | 51.6 / 186.4 | 51.1 / 177.8 |
| History | 125.4 / 317.6 | 124.2 / 313.4 |
| Responsive | 116.5 / 321.2 | 115.4 / 310.7 |

The full repeat matched all forecasts, sensor counts and scored results byte for byte. The previous [camera-only gains](../distant/RESULTS.md) remain distinct from this combined test.

| Artifact | SHA-256 |
|---|---|
| Forecast manifest | `94ba5d6591e1572445298431f24e570a55a6949100981e99be6a56eb76d0562a` |
| Scores | `4073818b6c127ecdee87cb614bba15482084eb6b94b278342940246521c817d7` |
| Public table | `4c99270f73cf9f793b57321e2e62f00919243b3ca34d010c4cc9e06f4eade523` |
| Timing sample | `44675512d3160652e9eda9a49a6ec9a522cdbdda1dc12c66324eacb38a12dcb4` |
