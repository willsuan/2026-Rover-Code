# Better travel estimates with half the camera updates

[Registered test](PROTOCOL.md) · [Locked reader](SELECTION.md) · [Uncertainty and glare](UNCERTAINTY.md) · [Rebuild](REPLAY.md)

**Advance stacked to a separate closed-loop simulation. The learned radius failed.** These are five-second simulated motion estimates using a synthetic planar camera. All comparisons are passive. Controller behavior, on-vehicle speed, unmodeled terrain, real exposure changes and a measured rover calibration remain unverified.

The [selected](SELECTION.md) 37,130-parameter component combines the earlier 5 Hz estimate, geometric measurements and a learned correction. It uses side requests, body rates, measured launch orientation and two eyes. It needs no wheel feedback. The baseline is the 10 Hz targeted reader. The held archive contains 6,144 presentations of 1,536 physical motions. We compared 26 estimators on those same inputs.

- **Low progress.** On 384 motions with four appearances each, mean endpoint error fell from 32.35 to 17.76 mm. The model reduced 80 mm violations from 126 to 20 views, while introducing 11 new ones. Mean error on the separate nominal-camera outage fell from 97.39 to 8.40 mm. Even on the corresponding clear view its error between images rose from 6.42 to 9.27 mm.
- **Other driving.** On uniform motion the mean fell from 26.93 to 18.34 mm. On 768 ordinary motions it fell from 8.22 to 5.47 mm. All six mount-shift means improved. Keep the independent mount check. A fully blind low-progress drive still averaged **561.20 mm**, identical to the reference.
- **Compute.** Total median time fell by 36.65% and 36.12%. The p95 cost of individual updates rose from 17.86 to 24.16 ms and from 19.02 to 24.92 ms. Two stacked updates took at least 100 ms in the first pass. A lower total does not establish a shorter worst-case response. Preserve an independent control deadline.
- **Failure under moving light.** On a separate paired subset, a bright moving veil more than tripled all three group means. The older keyframe reader fared better than stacked under that stress. The radius missed most of the severe deterioration. Do not use it in place of independent checks on incoming images.

## Paired results

| Group | Motions | Endpoint Δ | Path Δ | Better / worse |
| --- | ---: | ---: | ---: | ---: |
| Low | 384 | -14.59 [-17.32, -12.20] | -4.23 [-5.45, -3.08] | 317 / 67 |
| Uniform | 384 | -8.59 [-10.51, -6.81] | -2.43 [-3.25, -1.62] | 262 / 122 |
| Ordinary | 768 | -2.75 [-3.18, -2.34] | -1.25 [-1.48, -1.03] | 530 / 238 |
| Low · gap | 384 | -88.99 [-101.93, -76.83] | -38.94 [-43.72, -34.49] | 370 / 14 |

These are paired differences in millimeters, stacked minus targeted, with 95% intervals from 4,000 bootstrap draws over physical motions. Comparisons use all 50 horizontal estimates, with the final estimate determining the endpoint.

## What else worked?

Mean endpoint errors in mm on the three main groups, nominal low progress and its outage. The 16 fixed rules share the same measurements. [Selection](SELECTION.md) fixed stacked as the candidate using the development cost. Hold's smaller errors in some of the final columns motivate a separate confirmation. Replacing the candidate after reading these rows would invalidate that comparison.

| Method | Low | Uniform | Ordinary | Low nominal | Low gap |
| --- | ---: | ---: | ---: | ---: | ---: |
| `prior` | 563.28 | 113.15 | 30.26 | 563.28 | 563.28 |
| `keyframe` | 28.06 | 33.64 | 18.76 | 20.98 | 38.18 |
| `stereo` | 105.88 | 45.82 | 9.30 | 14.16 | 98.02 |
| `targeted` | 32.35 | 26.93 | 8.22 | 11.88 | 97.39 |
| `direct_0_0` | 66.55 | 44.07 | 10.38 | 15.78 | 15.32 |
| `direct_0_0.75` | 63.59 | 44.09 | 10.38 | 15.78 | 15.33 |
| `direct_0.1_0` | 61.63 | 40.08 | 9.81 | 12.58 | 13.66 |
| `direct_0.1_0.75` | 58.77 | 40.10 | 9.81 | 12.58 | 13.67 |
| `direct_0.35_0` | 56.85 | 36.40 | 9.38 | 10.14 | 12.07 |
| `direct_0.35_0.75` | 54.14 | 36.43 | 9.38 | 10.14 | 12.09 |
| `direct_1_0` | 54.70 | 34.51 | 9.53 | 9.97 | 11.94 |
| `direct_1_0.75` | 52.25 | 34.47 | 9.53 | 9.97 | 11.95 |
| `checked_0_0` | 67.04 | 44.39 | 10.38 | 15.94 | 16.63 |
| `checked_0_0.75` | 64.15 | 44.45 | 10.38 | 15.94 | 16.65 |
| `checked_0.1_0` | 62.18 | 40.93 | 10.87 | 13.47 | 15.35 |
| `checked_0.1_0.75` | 59.35 | 41.00 | 10.87 | 13.47 | 15.36 |
| `checked_0.35_0` | 58.21 | 38.66 | 12.24 | 12.20 | 14.42 |
| `checked_0.35_0.75` | 55.45 | 38.75 | 12.24 | 12.20 | 14.43 |
| `checked_1_0` | 58.15 | 39.07 | 14.30 | 13.19 | 15.07 |
| `checked_1_0.75` | 55.69 | 39.06 | 14.30 | 13.19 | 15.09 |
| `instant` | 17.95 | 19.99 | 8.19 | 8.91 | 9.50 |
| `memory` | 18.57 | 19.38 | 7.90 | 8.95 | 9.47 |
| `residual` | 16.78 | 18.10 | 6.12 | 7.87 | 8.85 |
| `stacked` | 17.76 | 18.34 | 5.47 | 7.81 | 8.40 |
| `hold` | 16.58 | 17.50 | 5.51 | 7.59 | 8.68 |
| `coarse` | 29.46 | 35.27 | 17.92 | 24.00 | 23.22 |

## Where the filter breaks

Each entry shows the 10 Hz targeted reader first and the 5 Hz stacked reader second, in mm. The 5 Hz reader still reports at 10 Hz. Odd estimates are between visual opportunities. Even estimates include any missing image slots. Means and p95 use per-motion averages within each group. Maxima use individual views. Normal, bands, dust and soft present the same motion four ways. A gap removes eight consecutive 10 Hz exposures in the normal view, four at 5 Hz. Blind removes the launch images too. The main groups exclude these two stresses and the shifted mounts.

| Group | Views | Endpoint | p95 | Max | Path | Odd | Even |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| Low | 1536 | 32.35 / 17.76 | 72.08 / 37.00 | 880.55 / 345.03 | 17.84 / 13.61 | 17.52 / 15.25 | 18.15 / 11.97 |
| Uniform | 1536 | 26.93 / 18.34 | 64.66 / 37.51 | 456.46 / 203.26 | 14.74 / 12.32 | 14.48 / 13.26 | 15.01 / 11.37 |
| Ordinary | 768 | 8.22 / 5.47 | 18.06 / 12.41 | 96.85 / 26.67 | 5.11 / 3.86 | 5.04 / 4.09 | 5.19 / 3.64 |
| Low · normal | 384 | 11.88 / 7.81 | 23.37 / 15.15 | 65.57 / 21.62 | 6.54 / 7.14 | 6.42 / 9.27 | 6.65 / 5.00 |
| Low · bands | 384 | 64.17 / 18.72 | 186.44 / 38.24 | 880.55 / 296.65 | 33.67 / 14.30 | 33.03 / 15.83 | 34.31 / 12.77 |
| Low · dust | 384 | 20.02 / 13.08 | 55.20 / 29.52 | 331.70 / 64.06 | 11.43 / 10.69 | 11.24 / 12.44 | 11.63 / 8.94 |
| Low · soft | 384 | 33.34 / 31.44 | 93.31 / 77.47 | 162.46 / 345.03 | 19.71 / 22.31 | 19.39 / 23.47 | 20.02 / 21.16 |
| Low · gap | 384 | 97.39 / 8.40 | 391.93 / 16.40 | 658.51 / 26.72 | 53.00 / 14.07 | 52.01 / 16.88 | 53.99 / 11.25 |
| Low · raised | 192 | 17.16 / 7.44 | 35.06 / 14.25 | 41.60 / 21.80 | 8.99 / 6.93 | 8.83 / 9.22 | 9.16 / 4.64 |
| Low · lowered | 192 | 36.55 / 9.85 | 163.93 / 22.14 | 506.37 / 73.32 | 19.94 / 8.34 | 19.58 / 10.35 | 20.29 / 6.34 |
| Low · pitch | 192 | 38.01 / 8.84 | 60.63 / 17.36 | 219.48 / 46.71 | 22.81 / 7.68 | 22.44 / 9.80 | 23.18 / 5.55 |
| Low · blind | 192 | 561.20 / 561.20 | 1297.69 / 1297.69 | 1427.74 / 1427.74 | 295.46 / 295.46 | 289.83 / 289.83 | 301.09 / 301.09 |
| Uniform · normal | 384 | 9.75 / 7.18 | 19.79 / 13.85 | 45.58 / 22.90 | 5.92 / 5.75 | 5.83 / 6.93 | 6.01 / 4.58 |
| Uniform · bands | 384 | 46.82 / 17.99 | 127.58 / 43.52 | 456.46 / 170.61 | 24.27 / 12.25 | 23.81 / 13.22 | 24.72 / 11.28 |
| Uniform · dust | 384 | 16.35 / 13.39 | 40.13 / 30.95 | 149.60 / 84.73 | 9.27 / 9.66 | 9.12 / 10.67 | 9.42 / 8.65 |
| Uniform · soft | 384 | 34.82 / 34.80 | 94.12 / 82.69 | 304.15 / 203.26 | 19.52 / 21.60 | 19.17 / 22.23 | 19.87 / 20.98 |
| Uniform · gap | 384 | 45.93 / 8.26 | 104.07 / 17.07 | 626.10 / 40.12 | 28.97 / 9.60 | 28.51 / 10.99 | 29.43 / 8.20 |
| Uniform · raised | 192 | 16.17 / 6.43 | 28.17 / 12.06 | 34.02 / 19.94 | 9.41 / 5.40 | 9.27 / 6.63 | 9.56 / 4.16 |
| Uniform · lowered | 192 | 16.48 / 8.38 | 59.61 / 16.80 | 121.59 / 52.99 | 11.59 / 6.53 | 11.44 / 7.55 | 11.74 / 5.52 |
| Uniform · pitch | 192 | 31.73 / 7.46 | 46.47 / 14.84 | 61.88 / 19.74 | 18.91 / 5.95 | 18.60 / 7.06 | 19.21 / 4.84 |
| Uniform · blind | 192 | 115.05 / 115.05 | 191.24 / 191.24 | 1556.37 / 1556.37 | 118.18 / 118.18 | 117.00 / 117.00 | 119.36 / 119.36 |

Each threshold column counts individual endpoint views above the limit, followed by the number newly over and the number recovered. A net improvement can conceal new failures. The last column reports available post-launch images as stereo pairs over scheduled 5 Hz slots.

| Group | >80 mm T / S | New / recovered | >200 mm T / S | New / recovered | Pairs |
| --- | ---: | ---: | ---: | ---: | ---: |
| Low | 126 / 20 | 11 / 117 | 20 / 4 | 3 / 19 | 38400 / 38400 |
| Uniform | 80 / 26 | 12 / 66 | 12 / 1 | 1 / 12 | 38400 / 38400 |
| Ordinary | 1 / 0 | 0 / 1 | 0 / 0 | 0 / 0 | 19200 / 19200 |
| Low · normal | 0 / 0 | 0 / 0 | 0 / 0 | 0 / 0 | 9600 / 9600 |
| Low · bands | 87 / 5 | 2 / 84 | 18 / 2 | 1 / 17 | 9600 / 9600 |
| Low · dust | 9 / 0 | 0 / 9 | 2 / 0 | 0 / 2 | 9600 / 9600 |
| Low · soft | 30 / 15 | 9 / 24 | 0 / 2 | 2 / 0 | 9600 / 9600 |
| Low · gap | 120 / 0 | 0 / 120 | 51 / 0 | 0 / 51 | 8064 / 9600 |
| Low · raised | 0 / 0 | 0 / 0 | 0 / 0 | 0 / 0 | 4800 / 4800 |
| Low · lowered | 20 / 0 | 0 / 20 | 9 / 0 | 0 / 9 | 4800 / 4800 |
| Low · pitch | 3 / 0 | 0 / 3 | 1 / 0 | 0 / 1 | 4800 / 4800 |
| Low · blind | 173 / 173 | 0 / 0 | 144 / 144 | 0 / 0 | 0 / 4800 |
| Uniform · normal | 0 / 0 | 0 / 0 | 0 / 0 | 0 / 0 | 9600 / 9600 |
| Uniform · bands | 47 / 4 | 0 / 43 | 7 / 0 | 0 / 7 | 9600 / 9600 |
| Uniform · dust | 5 / 1 | 0 / 4 | 0 / 0 | 0 / 0 | 9600 / 9600 |
| Uniform · soft | 28 / 21 | 12 / 19 | 5 / 1 | 1 / 5 | 9600 / 9600 |
| Uniform · gap | 42 / 0 | 0 / 42 | 3 / 0 | 0 / 3 | 8064 / 9600 |
| Uniform · raised | 0 / 0 | 0 / 0 | 0 / 0 | 0 / 0 | 4800 / 4800 |
| Uniform · lowered | 5 / 0 | 0 / 5 | 0 / 0 | 0 / 0 | 4800 / 4800 |
| Uniform · pitch | 0 / 0 | 0 / 0 | 0 / 0 | 0 / 0 | 4800 / 4800 |
| Uniform · blind | 90 / 90 | 0 / 0 | 9 / 9 | 0 / 0 | 0 / 4800 |

## Why the radius fails

The [uncertainty check](UNCERTAINTY.md) requires coverage of the entire 50-estimate path for every appearance of a motion. On low progress the learned radius covered 363 / 384 (94.53%). It needed at least 365. The separate pose decision survives this failure. The radius cannot authorize a drive.

The first two columns after the group give all-time coverage counts and mean radii in mm for fixed / elapsed / recurrent. The remaining columns describe the recurrent estimate. The final columns count actual errors over 80 mm when the estimated radius is at most 80 mm. They use individual updates and endpoints, respectively. Narrow positions can still be wrong.

| Group | Motions | Covered F / E / R | Mean F / E / R | Median / p95 / max R | Narrow % | Misses / narrow steps | Misses / narrow ends |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| Low | 384 | 379 / 377 / 363 | 355.99 / 329.29 / 96.47 | 78.26 / 227.01 / 1124.75 | 51.60 | 3 / 39630 | 0 / 911 |
| Uniform | 384 | 384 / 383 / 379 | 355.99 / 329.29 / 98.15 | 75.22 / 244.91 / 1580.58 | 54.25 | 0 / 41665 | 0 / 826 |
| Ordinary | 768 | 768 / 768 / 768 | 355.99 / 329.29 / 35.73 | 33.84 / 63.23 / 223.52 | 98.12 | 0 / 37677 | 0 / 768 |
| Low · normal | 384 | 384 / 384 / 384 | 355.99 / 329.29 / 57.36 | 50.86 / 129.17 / 409.48 | 83.44 | 0 / 16020 | 0 / 384 |
| Low · bands | 384 | 380 / 380 / 370 | 355.99 / 329.29 / 90.16 | 78.58 / 189.69 / 687.92 | 51.74 | 3 / 9934 | 0 / 215 |
| Low · dust | 384 | 384 / 384 / 382 | 355.99 / 329.29 / 84.80 | 74.45 / 175.42 / 692.28 | 58.00 | 0 / 11136 | 0 / 297 |
| Low · soft | 384 | 383 / 381 / 379 | 355.99 / 329.29 / 153.58 | 135.86 / 309.22 / 1124.75 | 13.23 | 0 / 2540 | 0 / 15 |
| Low · gap | 384 | 361 / 363 / 384 | 355.99 / 329.29 / 116.13 | 63.30 / 383.73 / 2988.66 | 65.36 | 0 / 12549 | 0 / 377 |
| Low · raised | 192 | 192 / 192 / 192 | 355.99 / 329.29 / 59.27 | 52.68 / 137.00 / 345.85 | 80.91 | 0 / 7767 | 0 / 192 |
| Low · lowered | 192 | 192 / 192 / 191 | 355.99 / 329.29 / 64.73 | 57.33 / 142.50 / 382.14 | 76.25 | 5 / 7320 | 0 / 185 |
| Low · pitch | 192 | 192 / 192 / 192 | 355.99 / 329.29 / 59.08 | 51.93 / 131.83 / 363.18 | 82.08 | 0 / 7880 | 0 / 192 |
| Low · blind | 192 | 52 / 37 / 43 | 355.99 / 329.29 / 301.51 | 306.47 / 508.31 / 872.18 | 5.96 | 1 / 572 | 0 / 0 |
| Uniform · normal | 384 | 384 / 384 / 384 | 355.99 / 329.29 / 49.56 | 47.39 / 94.66 / 294.94 | 92.33 | 0 / 17728 | 0 / 384 |
| Uniform · bands | 384 | 384 / 383 / 382 | 355.99 / 329.29 / 90.98 | 78.58 / 191.06 / 1580.58 | 51.89 | 0 / 9962 | 0 / 173 |
| Uniform · dust | 384 | 384 / 384 / 382 | 355.99 / 329.29 / 82.09 | 72.71 / 169.69 / 540.41 | 61.88 | 0 / 11880 | 0 / 265 |
| Uniform · soft | 384 | 384 / 384 / 383 | 355.99 / 329.29 / 169.97 | 153.36 / 339.92 / 973.54 | 10.91 | 0 / 2095 | 0 / 4 |
| Uniform · gap | 384 | 382 / 382 / 384 | 355.99 / 329.29 / 108.88 | 60.01 / 360.02 / 2630.86 | 73.41 | 0 / 14095 | 0 / 382 |
| Uniform · raised | 192 | 192 / 192 / 192 | 355.99 / 329.29 / 49.36 | 47.35 / 95.21 / 263.33 | 92.21 | 0 / 8852 | 0 / 192 |
| Uniform · lowered | 192 | 192 / 192 / 192 | 355.99 / 329.29 / 55.91 | 52.69 / 108.08 / 335.42 | 86.75 | 0 / 8328 | 0 / 186 |
| Uniform · pitch | 192 | 192 / 192 / 192 | 355.99 / 329.29 / 49.83 | 47.17 / 91.51 / 274.37 | 92.43 | 0 / 8873 | 0 / 192 |
| Uniform · blind | 192 | 185 / 158 / 156 | 355.99 / 329.29 / 272.27 | 279.08 / 442.61 / 660.51 | 5.94 | 1 / 570 | 0 / 0 |

## Light can move while the ground stands still

Moving a synthetic bright region over both eyes caused a large error even with unchanged geometry and the same motion. The [glare protocol](UNCERTAINTY.md#saturation-stress) uses 384 paired normal presentations, excluded from selection. Values in mm compare clean → glare, with per-motion intervals for the change. The earlier keyframe reader gives up accuracy in clear conditions but handles this particular stress much better.

| Group | n | Reader | Mean | Δ [95%] | p95 | Max | >80 mm | >200 mm |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| Low | 96 | targeted | 12.63 → 365.03 | 352.41 [304.01, 401.03] | 24.14 → 873.44 | 65.57 → 963.70 | 0 → 88 | 0 → 65 |
| Low | 96 | stacked | 7.53 → 60.06 | 52.53 [46.52, 58.72] | 14.38 → 121.68 | 19.19 → 135.34 | 0 → 25 | 0 → 0 |
| Low | 96 | keyframe | 22.30 → 25.57 | 3.27 [1.66, 4.88] | 48.00 → 52.65 | 74.31 → 69.92 | 0 → 0 | 0 → 0 |
| Uniform | 96 | targeted | 9.63 → 81.32 | 71.68 [57.40, 88.73] | 19.81 → 201.52 | 29.90 → 452.38 | 0 → 30 | 0 → 5 |
| Uniform | 96 | stacked | 7.64 → 52.45 | 44.81 [38.76, 50.74] | 14.51 → 106.46 | 19.93 → 134.01 | 0 → 19 | 0 → 0 |
| Uniform | 96 | keyframe | 30.07 → 30.40 | 0.34 [-1.61, 2.21] | 69.47 → 68.94 | 96.25 → 105.27 | 1 → 2 | 0 → 0 |
| Ordinary | 192 | targeted | 8.06 → 31.24 | 23.18 [19.66, 26.87] | 18.13 → 84.67 | 28.73 → 166.31 | 0 → 11 | 0 → 0 |
| Ordinary | 192 | stacked | 5.32 → 60.59 | 55.27 [50.01, 60.38] | 12.38 → 122.29 | 19.81 → 189.73 | 0 → 53 | 0 → 0 |
| Ordinary | 192 | keyframe | 19.52 → 20.97 | 1.45 [0.54, 2.36] | 55.01 → 57.76 | 79.94 → 85.15 | 0 → 3 | 0 → 0 |

The recorded clipped fraction changed from 0.00% to 10.01%. Counts below use the original radius with no adjustment.

| Group | Covered clean / glare | Clean misses / narrow steps | Glare misses / narrow steps |
| --- | ---: | ---: | ---: |
| Low | 96 / 44 | 0 / 3970 | 238 / 2860 |
| Uniform | 96 / 55 | 0 / 4409 | 201 / 2924 |
| Ordinary | 192 / 93 | 0 / 9423 | 854 / 7438 |

## How much time is left?

Use the same 384 five-second presentations in each order. Time a warm reader on one CPU thread per numerical library on a shared Apple M4 laptop. Include stream initialization, all fresh image processing and the earlier 5 Hz reader used inside stacked. Totals cover all 50 estimates. Update rows exclude initialization. Break out the image updates separately. Rendering, live camera transport, loading model files, command handling and the separate uncertainty overlay are outside the measurement.

| Pass | Method | Scope | n | Median ms | p95 | p99 | Max | ≥20 ms | ≥100 ms |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| 1 | T | drive | 384 | 569.14 | 780.69 | 864.94 | 1072.57 | 384 | 360 |
| 1 | T | updates | 19200 | 10.89 | 17.86 | 23.53 | 104.10 | 427 | 1 |
| 1 | T | delivered | 17616 | 11.31 | 18.06 | 24.16 | 104.10 | 427 | 1 |
| 1 | T | initial | 384 | 1.46 | 3.05 | 3.72 | 6.17 | 0 | 0 |
| 1 | T | missing | 1584 | 0.78 | 2.10 | 3.09 | 8.74 | 0 | 0 |
| 1 | S | drive | 384 | 360.57 | 626.09 | 689.23 | 912.16 | 384 | 360 |
| 1 | S | updates | 19200 | 0.87 | 24.16 | 33.30 | 112.76 | 1912 | 2 |
| 1 | S | between | 9600 | 0.34 | 0.86 | 1.31 | 16.85 | 0 | 0 |
| 1 | S | initial | 384 | 8.79 | 14.00 | 19.76 | 28.62 | 4 | 0 |
| 1 | S | missing | 792 | 0.62 | 1.48 | 2.50 | 9.18 | 0 | 0 |
| 1 | S | updated | 8808 | 14.23 | 28.51 | 38.73 | 112.76 | 1912 | 2 |
| 2 | T | drive | 384 | 600.13 | 817.70 | 876.00 | 937.02 | 384 | 360 |
| 2 | T | updates | 19200 | 11.69 | 19.02 | 23.23 | 81.60 | 635 | 0 |
| 2 | T | delivered | 17616 | 12.14 | 19.21 | 23.59 | 81.60 | 635 | 0 |
| 2 | T | initial | 384 | 1.55 | 3.15 | 4.89 | 11.84 | 0 | 0 |
| 2 | T | missing | 1584 | 0.79 | 2.10 | 2.54 | 4.59 | 0 | 0 |
| 2 | S | drive | 384 | 383.34 | 617.31 | 658.03 | 714.95 | 384 | 360 |
| 2 | S | updates | 19200 | 0.91 | 24.92 | 32.36 | 66.04 | 2259 | 0 |
| 2 | S | between | 9600 | 0.36 | 0.92 | 1.43 | 8.13 | 0 | 0 |
| 2 | S | initial | 384 | 9.00 | 14.26 | 17.24 | 22.86 | 2 | 0 |
| 2 | S | missing | 792 | 0.54 | 1.59 | 2.01 | 3.10 | 0 | 0 |
| 2 | S | updated | 8808 | 15.24 | 28.64 | 35.66 | 66.04 | 2259 | 0 |

- Pass 1 saved 36.65% at the drive median. Stacked was faster in 368 pairs.
- Pass 2 saved 36.12% at the drive median. Stacked was faster in 376 pairs.

## Numerical agreement

Both orders regenerated all observations and checked the timed positions against the archived predictions. The 22 streaming comparisons covered 6,758,400 updates with maximum pose discrepancy 6.66e-16. The pose-and-time rule returned `true` for a separate simulation. All radius results above remain visible regardless of this decision.

Use the [replay commands](REPLAY.md) to rebuild. SHA-256 identities bind the numerical evidence. New raw timing records and their final verdict digest will vary.

| Artifact | Identity |
| --- | --- |
| selection | `64b72ef5b7e085244d1fcaff08829d501c30d9b5154d1b13a9ea7e5a24da67f1` |
| score | `cd883a97376c716557535616c5d8373814315d6aef5d5a0b24b1353aa7c5b0d6` |
| diagnostic | `b331196f30b132e8e1f768d32f5e1c6d7f97b19110a3cf7229918d56b1d6eb95` |
| timed | `2e7e67e0027432ca3554a848e18a5d7a9d56e2e29681cc51d85b6b3d25043f1b` |
| verdict | `fb0ad33c558da448ed6615e44790a3db3f5629c13fdb5a3eb920fb72feabf73d` |
