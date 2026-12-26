# Where the CPU time went

[Protocol](PROTOCOL.md) · [Unmodified forecasts](../RESULTS.md) · [Timing code](timing.py) · [Report identities](../locks/followups.json)

A complete unbatched student decision fell from **3.04 to 2.11 ms** at the median on a laptop and **8.20 to 6.07 ms** on an Alpine CPU. The speedup came from computing the sensor features more efficiently. The network weights and command menu were fixed. Both forward and reverse passes cleared the timing criterion on each host.

## Scope

Each call includes checking already decoded observations, processing the camera and past telemetry, forecasting all seven candidates, applying the geometric and calibrated screens and evaluating five goals. The 256 evenly spaced development starts use one thread per numerical library. Exclude cold initialization, I/O, pose recording, scoring and video model inference. The disparity is already available. No time here covers physical imaging, stereo reconstruction, ROS, the vehicle bus, actuation or a real-time scheduler.

Each cell is median / 95th percentile in milliseconds. Times include the entire call unless the row says otherwise.

| Path | M4 forward | M4 reverse | Alpine x86 forward | Alpine x86 reverse |
|---|---:|---:|---:|---:|
| Student, original | 3.041 / 4.003 | 3.043 / 4.180 | 8.199 / 8.581 | 8.204 / 8.650 |
| Student, accelerated | 2.108 / 3.412 | 2.087 / 2.849 | 6.069 / 6.358 | 6.027 / 6.433 |
| Student head alone | .349 / .664 | .349 / .530 | 1.141 / 1.207 | 1.110 / 1.203 |
| Student inputs alone | 1.565 / 2.270 | 1.564 / 2.198 | 4.505 / 4.770 | 4.467 / 4.834 |
| Primary | 2.259 / 3.261 | 2.276 / 3.066 | 6.476 / 6.787 | 6.452 / 6.869 |
| Ensemble | 3.502 / 4.808 | 3.495 / 4.861 | 9.876 / 10.344 | 9.859 / 10.599 |
| Small control | 2.125 / 2.924 | 2.069 / 3.205 | 6.081 / 6.348 | 6.014 / 6.430 |
| Wheel-free | 1.213 / 1.819 | 1.237 / 1.936 | 3.620 / 3.798 | 3.567 / 3.878 |
| Earlier paired method | 1.708 / 2.549 | 1.636 / 2.402 | 4.774 / 5.083 | 4.710 / 5.047 |

Across both orders the accelerated student's maximum was 4.615 ms locally and 6.662 ms on Alpine, with zero calls over 100 ms. Its initialization took 4.44–4.56 ms and 18.31–18.42 ms respectively. Timing the head in isolation would substantially understate the cost.

## Correctness limits

Both machines compared the new inputs to their own original implementation on 1,024 development starts in each of six conditions. All checked fields agreed byte for byte within each machine. Cross-machine byte identity is a different question. The separate [portable parity check](../README.md) predates final calibration. The full calibrated recheck of all held panels against the training framework remains **unrun**. Keep these profiles for offline use.

After [the basic cluster build](../cluster/README.md), use [accelerate.sh](../cluster/accelerate.sh) for the additional native module. Run [the input audit](../cluster/input-check.sh) before [the timing and reconciliation functions](../cluster/portable.sh). Each benchmark report preserves the two orders and their separate distributions. A speed improvement confers no permission to actuate.
