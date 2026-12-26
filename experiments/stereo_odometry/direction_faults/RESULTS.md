# A calibrated distance helps most when heading is independently observed

**A development-only distance multiplier improved horizontal RMS and endpoint error with the frozen Steady filter in all eight route and image combinations.** On recorded section 12, horizontal RMS dropped from 1.523 to 0.542 m and the horizontal endpoint from 2.700 to 0.810 m. The spatial endpoint was still **5.822 m** because the altitude estimate drifted. On recorded 20 the corresponding horizontal figures were 1.393 → 0.816 m and 2.417 → 1.578 m.

These are [Devon Island pushcart recordings](https://asrl.utias.utoronto.ca/datasets/devon-island-rover-navigation/rover-traverse.html) with a separate sun sensor and inclinometer. The two sections appeared in the previous direction selection. This is a paired retrospective test on a rig with the required measurements. The three image disturbances and all angle faults are artificial. Measured launch attitude is held fixed throughout. No subsequent position fix enters any forecast.

[Fixed controls and thresholds](PROTOCOL.md) · [Camera-only results](../path_fit/RESULTS.md) · [All 864 measurements](comparisons.csv)

## Which part made the difference?

Factory and Scalar use the identical adaptive stereo motion, except Scalar applies the [fixed distance multiplier](../path_fit/SELECTION.md) 0.9944908845210132 to translation. Each cell below is horizontal **RMS / terminal error in metres** with the original measured angle stream. Vision has no in-motion direction updates. Anchored is the older tilt and sun method.

| Section | Images | Scalar + Vision | Scalar + Anchored | Factory + Steady | Scalar + Steady |
|---|---|---:|---:|---:|---:|
| 12 | Recorded | 19.849 / 43.528 | 2.246 / 3.852 | 1.523 / 2.700 | 0.542 / 0.810 |
| 12 | Glare | 24.807 / 54.431 | 1.966 / 3.376 | 1.786 / 3.295 | 1.252 / 2.220 |
| 12 | Unequal | 24.353 / 53.528 | 1.950 / 3.442 | 2.093 / 3.469 | 1.515 / 2.481 |
| 12 | Veil | 26.494 / 57.700 | 1.784 / 3.152 | 2.547 / 4.473 | 2.140 / 3.759 |
| 20 | Recorded | 7.213 / 12.239 | 2.619 / 4.339 | 1.393 / 2.417 | 0.816 / 1.578 |
| 20 | Glare | 9.211 / 15.591 | 2.520 / 4.188 | 1.379 / 2.297 | 0.649 / 1.227 |
| 20 | Unequal | 10.281 / 17.770 | 2.406 / 4.005 | 1.253 / 2.016 | 0.410 / 0.647 |
| 20 | Veil | 8.090 / 13.605 | 2.584 / 4.296 | 1.356 / 2.342 | 0.736 / 1.432 |

All cameras preserved 2,765 intervals per replay on 12 and 1,442 on 20. Steady improved on Vision under all eight measured-direction conditions for every camera. The stronger [original decision](../sky/PROTOCOL.md) also requires beating Anchored on both horizontal errors. Factory passed six of eight, losing on 12 under unequal exposure and veil. Scalar, Response and Learned each passed seven, losing under veil on 12. That failure matters for a camera with reduced contrast.

Scalar passed all eight [camera comparison checks](PROTOCOL.md) against Factory with Steady. The independent direction observations did most of the work on drift. Once heading error was smaller, the reduction in distance bias made a substantial difference to horizontal position. The filter's uncertainty propagation also uses estimated distance, so changing scale can change the subsequent angular weighting slightly.

### The remaining spatial error

For Scalar with Steady the original image sequences measured the following.

| Section | Travel m | Spatial endpoint m | Vertical p95 m | Bearing p95 ° | 10 m chord median / p95 mm | 25 m p95 mm |
|---|---:|---:|---:|---:|---:|---:|
| 12 | 557.10 | 5.822 | 5.162 | 0.732 | 17.83 / 50.97 | 81.32 |
| 20 | 290.63 | 1.578 | 0.243 | 0.924 | 20.04 / 60.41 | 77.64 |

On 12 the common veil raised the spatial endpoint to 10.323 m and vertical p95 to 8.844 m. Even in the recorded case the filter downweighted 509 of 679 tilt observations. This is an internal innovation check. It cannot establish a fault in the inclinometer. Translation error, timing error, sensor alignment and model error can all contribute.

## How the direction faults changed the answer

Each route column uses **recorded images and the Scalar camera**, with horizontal RMS / endpoint in metres. The next column gives the worst endpoint across both routes and all four image conditions for this camera. The final count requires strictly lower horizontal RMS and terminal error than its own Vision control. No direction input is a numerical control.

| Direction case | Section 12 | Section 20 | Worst of eight m | Beats Vision |
|---|---:|---:|---:|---:|
| Recorded | 0.542 / 0.810 | 0.816 / 1.578 | 3.759 | 8/8 |
| Middle third without sun | 4.699 / 7.696 | 0.269 / 0.543 | 12.660 | 8/8 |
| Every seventh sun angle jumps 30° | 0.663 / 1.104 | 0.712 / 1.380 | 4.130 | 8/8 |
| Persistent 3° sun bias | 5.675 / 12.724 | 4.005 / 7.942 | 12.724 | 8/8 |
| No sun | 19.375 / 42.232 | 7.278 / 12.348 | 55.251 | 4/8 |
| No direction readings | 19.849 / 43.528 | 7.213 / 12.239 | 57.700 | Control |
| Transport latency | 1.692 / 3.008 | 0.442 / 0.354 | 6.949 | 8/8 |
| Common mount offset | 4.849 / 7.653 | 4.247 / 6.970 | 7.653 | 8/8 |
| Latency, outage and tilt vibration | 1.980 / 3.544 | 0.533 / 0.245 | 7.619 | 8/8 |

**A plausible persistent error is dangerous to this comparison.** On recorded 12, the large intermittent jumps led to 97 rejected sun readings. The 3° bias led to zero outright sun rejections. The filter downweighted 110 readings but the final horizontal error reached 12.724 m. Beating unaided vision alone is a weak performance criterion.

Under Transport on recorded 12 the filter used 423 of 686 arriving sun readings. It marked the other 263 as expired. Of the 679 original tilt readings, one arrived after the final exposure and 252 expired. On 20, some disturbances improved the measured error. Removing the middle third of the sun readings on the recorded stream lowered the endpoint from 1.578 to 0.543 m. This illustrates the sensitivity of the combined estimate on that particular trajectory. It does not establish a useful policy of discarding readings.

With tilt alone, all four camera corrections improved both horizontal errors on the four views of 12 and failed to do so on the four views of 20. With no angle readings, all nine original observer controls matched the [independent rotation calculation](../sky/CONTROL.md) at every position. The largest numerical distance between the rounded rotation round trip and direct visual integration was 14.283 micrometres across all trials.

## Learned corrections alongside an independent heading

Both learned variants passed all eight camera comparison checks against Factory plus Steady using the recorded directions. Against Scalar plus Steady, **Response passed four** and **Learned passed six**. Response adjusts only scale based on motion and support. Learned is the Joint model, whose earlier [camera-only test failed](../path_fit/RESULTS.md).

* On recorded 20, Learned plus Steady lowered horizontal RMS / endpoint from 0.816 / 1.578 to 0.368 / 0.667 m relative to Scalar. With no angle measurements the same learned correction had raised the camera-only errors from 7.213 / 12.239 to 9.515 / 16.602 m.
* On recorded 12, Learned plus Steady raised both errors from 0.542 / 0.810 to 0.720 / 1.405 m. Its other failure was higher RMS on 20 under unequal exposure. Response had a larger endpoint in all four views of 12.
* Averaged equally across all eight image cases, Learned plus Steady lowered RMS from 1.007 to 0.827 m relative to Scalar with the original direction readings. The combined transport, sun outage and tilt vibration reversed that result, 2.057 → 2.178 m.

Carry **Scalar plus Steady as an offline reference** for a rig with those independent directions. Retain Anchored as a control. A new rig needs its own calibration. Neither the learned camera nor the sensor fusion results establish adequate field accuracy, especially for altitude, prolonged loss or a biased reference.

## Verification and time

The original measured camera and all three unaltered direction forecasts matched the archived clean controls for 12 and 20 exactly. All 288 combinations of route, image condition, camera and angle stream used identical sensor histories for the same angle scenario and route. The three scored readers give 864 table rows. These are correlated comparisons. We sealed all predictions before reading positions. A complete repeat of the direction forecasts and a second scoring pass reproduced all files byte for byte.

A separate single-worker arm64 run measured 67,312 angle updates per reader in each of two orders on recorded and unequal exposure, Factory and Scalar, both sections and the recorded, Transport, combined and blind angle cases. Input assembly, stereo estimation, path integration and scoring were excluded. Initialization was included in the first update. Timed paths and update counts matched the stored forecasts exactly.

| Reader | First median / p95 µs | Reverse median / p95 µs | Peak ms |
|---|---:|---:|---:|
| Anchored | 17.88 / 51.04 | 17.92 / 52.13 | 1.15 |
| Steady | 44.83 / 152.50 | 44.71 / 149.46 | 1.82 |

| Local record | SHA-256 |
|---|---|
| Forecast manifest | `6d3ce1f875098c9f68636f00a6a4e536deb1c6f4fd59ba56987c387454e5a4aa` |
| Scoring report | `fb87ff659ecdcb513ac1f425480b7b69360862bba743dd1bcb3bfcb9c5bb99e1` |
| Aggregate table | `b70b7dd9084c237750ac1635642aaa24c0ee5e6fa061ff4a5befee71212fb35e` |
| Timing sample | `4d49967c8ea422647a40ed7d1791c97342488be8bea527932ec79d21718a12dd` |
