# An image offset that failed the motion test

**Keep the current camera reader.** The rotation test detected a +0.4 pixel offset in each coordinate at the working resolution. Subtracting it from the optical rays increased horizontal RMS, terminal horizontal error and p95 bearing error in all eight comparisons. Both sections failed the [frozen criteria](PROTOCOL.md). This experiment leaves the source of the much larger heading drift unresolved.

This is a retrospective comparison on the [Devon Island pushcart](https://asrl.utias.utoronto.ca/datasets/devon-island-rover-navigation/rover-traverse.html). The scenes and camera motion are recorded. Shared glare, unequal exposure and veil are added to those same exposures. The launch orientation is used only for scoring. The [development record](SELECTION.md) and tested code were committed before applying the new methods to 12 and 20.

## Moving only the optical rays

Stock reproduced every previous adaptive observation. Rays used identical exposure decisions, descriptor correspondences, stereo disparities and full-resolution retry decisions before shifting the coordinates. Both retained all 2,765 intervals per view on 12 and all 1,442 per view on 20. Each stream on 12 retained one accepted step-length error above 200 mm. No such step occurred on 20, and neither method introduced an error above 1 m.

Each arrow gives Stock → Rays. Errors are measured against the survey from the observed launch frame. Bearing uses horizontal directions of surveyed and estimated 10 m chords. The final column gives the number of 10 m windows with a connected chain and an absolute distance error at most 100 mm, out of 2,714 per view on 12 or 1,220 on 20.

| Section | Image condition | Horizontal RMS m | Horizontal endpoint m | Bearing p95 ° | 10 m successes |
|---|---|---:|---:|---:|---:|
| 12 | Recorded | 20.01 → 20.32 | 43.94 → 44.50 | 9.747 → 9.824 | 2,700 → 2,692 |
| 12 | Glare | 24.97 → 25.23 | 54.88 → 55.35 | 12.405 → 12.459 | 2,696 → 2,688 |
| 12 | Unequal | 24.51 → 24.78 | 53.97 → 54.43 | 12.205 → 12.252 | 2,700 → 2,693 |
| 12 | Veil | 26.62 → 26.91 | 58.06 → 58.56 | 12.641 → 12.696 | 2,693 → 2,689 |
| 20 | Recorded | 7.32 → 7.55 | 12.40 → 12.76 | 3.575 → 3.653 | 1,104 → 1,084 |
| 20 | Glare | 9.32 → 9.55 | 15.74 → 16.11 | 4.506 → 4.589 | 1,019 → 983 |
| 20 | Unequal | 10.38 → 10.59 | 17.90 → 18.23 | 5.460 → 5.522 | 1,010 → 980 |
| 20 | Veil | 8.19 → 8.43 | 13.76 → 14.13 | 3.824 → 3.905 | 1,079 → 1,056 |

The three disturbed conditions on 12 averaged 25.37 → 25.64 m horizontal RMS and 12.417° → 12.469° p95 bearing error. On 20 the means were 9.29 → 9.52 m and 4.597° → 4.672°. The required 15% reductions failed for both recorded and disturbed conditions on both sections. The smaller 5% regression ceilings on horizontal RMS, endpoint and bearing held.

Both sections exceeded the permitted 2 mm increases in 10 m median and p95 distance errors. On 20, glare lost 36 successes and unequal exposure lost 30. Both exceed two percentage points. The 25 m p95 changes stayed within 10 mm.

## Sign, sampling and rescaling

On the original views, three different approaches to centring give the following estimates. **Opposite** is the wrong-sign control. Each method's optional scale was fitted to original 22, 08 and 21 only. Errors below are absolute 10 m chord errors in millimetres. The final column gives the unscaled terminal spatial error in metres.

| Section | Method | Factory median / p95 | Scaled median / p95 | Spatial endpoint m |
|---|---|---:|---:|---:|
| 12 | Stock | 40.72 / 76.85 | 17.79 / 49.91 | 57.21 |
| 12 | Rays | 43.23 / 80.13 | 17.81 / 51.01 | 57.92 |
| 12 | Patch | 62.04 / 98.65 | 18.96 / 52.66 | 64.50 |
| 12 | Precise | 62.42 / 98.93 | 20.82 / 53.89 | 62.94 |
| 12 | Opposite | 38.23 / 74.03 | 17.93 / 49.30 | 56.52 |
| 20 | Stock | 67.06 / 111.63 | 19.76 / 60.44 | 12.56 |
| 20 | Rays | 69.93 / 114.14 | 20.20 / 60.80 | 12.96 |
| 20 | Patch | 88.42 / 132.23 | 20.17 / 60.10 | 13.54 |
| 20 | Precise | 91.13 / 135.22 | 19.75 / 59.49 | 13.48 |
| 20 | Opposite | 64.41 / 108.40 | 19.68 / 60.12 | 12.16 |

The sign reversal reduced unscaled RMS on the recorded routes to 19.71 and 7.08 m, gains of only 1.5% and 3.2%. Rescaling largely erased its distance advantage. A detector can fail a symmetry check and still partially cancel a different error in localization or calibration. These results cannot identify which mechanism caused the cancellation.

**Patch broke the camera chain in shared glare on 12.** It retained 2,764 of 2,765 intervals, but only the first 574 remained anchored to the launch frame. Its 0.82 m prefix RMS is a partial result. It could connect 2,664 of 2,714 windows and passed 2,518. This is the only lost evaluation interval among the five cameras. On 20, switching to Precise reduced original successes from 1,104 to 773 even without losing an interval.

The distance diagnostic deserves a separate check. Under unequal exposure on 20, multiplying the unmodified translations by 0.9944908845210132 improved 10 m p95 error from 123.21 to 69.69 mm and successes from 1,010 to 1,217. The horizontal endpoint remained 17.77 m off and the p95 bearing stayed 5.460°. A constant positive multiplier cannot turn a path. This number is specific to the recorded rig and has no place in CU calibration without new measurements.

The [full table](comparisons.csv) includes supported and paired distances, every development ablation, local bend errors, terminal spatial errors, coverage and all four exposure conditions. Windows overlap. Each repeated condition uses the same underlying physical section.

## Runtime and verification

A single numerical worker on an arm64 host ran Python 3.11.15, NumPy 1.26.4 and OpenCV 4.11.0. Each order measures 512 intervals per method, from four 16-interval clips per section in all four image conditions. Warm each camera on the first four exposures. Rotate the starting method across clips, then reverse the order. Include setup and the first frame with the first interval, plus exposure conditioning, matching, recovery, solving and observation recording. Exclude archive decoding, artificial light generation and extra correspondence checks. Every timed camera output reproduced between the two orders.

| Method | First median / p95 ms | Reverse median / p95 ms | Over 100 ms, first / reverse |
|---|---:|---:|---:|
| Stock | 27.33 / 47.58 | 27.28 / 45.52 | 8 / 6 |
| Rays | 27.48 / 47.74 | 27.39 / 45.85 | 8 / 5 |
| Patch | 27.41 / 47.96 | 27.23 / 44.43 | 5 / 5 |
| Precise | 27.57 / 46.91 | 27.34 / 47.83 | 6 / 4 |
| Opposite | 27.46 / 45.30 | 27.51 / 45.38 | 6 / 6 |

Small timing differences on this shared host do not establish a speedup. Peak update times reached 219.41 ms for Stock and 209.85 ms for Rays.

| Local evidence | SHA-256 |
|---|---|
| Evaluation camera split | `e124c4c92fef07b9a710f5027f5c7ec76c6b9a008a39763f33dc8bedaf04bc87` |
| Evaluation report, repeated | `7f16ae86fad503e3a9d28d936e2ce356ad9f4290fb7fdf13e4715b1fc76867ff` |
| Timing sample | `bb25749b463a58bcf9340f97a3108c094fdaf5f0782e36116a81444715f76d5d` |
