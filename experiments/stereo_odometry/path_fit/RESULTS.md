# Calibration helped distance. Learned turn corrections failed transfer.

**Keep the existing angular estimates. Test a measured distance calibration on the intended rig.** On two previously studied [Devon Island pushcart sections](https://asrl.utias.utoronto.ca/datasets/devon-island-rover-navigation/rover-traverse.html), a single development-only multiplier passed the separate [distance criteria](PROTOCOL.md) on each route. The learned angular model failed during development and again on each evaluation route. It is unsuitable as a general correction.

The comparison used the original adaptive camera histories and the same received image interventions as the preceding [exposure study](../exposure_transfer/RESULTS.md). All forecasts reproduced before scoring. Eight cases use two physical recordings. Their windows overlap. The artificial disturbances do not measure weather or fault frequency. This is a paired retrospective comparison with the [choice frozen before application](SELECTION.md).

## The simple correction

The common multiplier 0.9944908845210132 came from 10 m chords on original 08, 21 and 22. It multiplies translation in the previous camera frame. It is specific to this rig. Each arrow gives Factory → Scalar. Each reported tail is a 95th percentile of absolute errors.

| Section | Condition | 10 m median mm | 10 m tail mm | 25 m tail mm | Within 100 mm at 10 m |
|---|---|---:|---:|---:|---:|
| 12 | Recorded | 40.72 → 17.79 | 76.85 → 49.91 | 139.47 → 74.17 | 2,700 → 2,710 |
| 12 | Glare | 41.96 → 17.37 | 79.88 → 50.11 | 145.35 → 76.82 | 2,696 → 2,710 |
| 12 | Unequal | 40.81 → 17.84 | 77.54 → 49.14 | 138.31 → 73.09 | 2,700 → 2,711 |
| 12 | Veil | 39.76 → 18.61 | 75.91 → 51.29 | 137.10 → 78.10 | 2,693 → 2,710 |
| 20 | Recorded | 67.06 → 19.76 | 111.63 → 60.44 | 212.32 → 76.05 | 1,104 → 1,218 |
| 20 | Glare | 73.03 → 23.40 | 119.91 → 66.20 | 240.76 → 101.97 | 1,019 → 1,216 |
| 20 | Unequal | 70.36 → 22.62 | 123.21 → 69.69 | 250.14 → 110.34 | 1,010 → 1,217 |
| 20 | Veil | 68.74 → 21.23 | 115.00 → 62.37 | 223.33 → 85.27 | 1,079 → 1,218 |

Every method preserved every interval and the same number of possible 10 m windows, 2,714 per view of 12 and 1,220 per view of 20. Across the three artificial conditions on 20 the number of successful windows increased from **3,108 to 3,651 of 3,660**. This is still a threshold on 3D endpoint separation, with no claim about direction. On 12, changing scale lowered the recorded horizontal endpoint only from 43.94 to 43.53 m and left the 10 m bearing p95 at 9.747°.

## What the models added

Drift and Twist adjust rotation with learned functions of distance or the current translation and rotation. Response changes only translation scale based on motion and track support. Joint, the preselected angular diagnostic, learns both changes. Each learned model includes the common distance adjustment. Here are errors on the two **recorded** image streams.

| Section | Model | Horizontal RMS m | Horizontal end m | Bearing p95 ° | 10 m median / p95 mm |
|---|---|---:|---:|---:|---:|
| 12 | Factory | 20.008 | 43.941 | 9.747 | 40.72 / 76.85 |
| 12 | Scalar | 19.849 | 43.528 | 9.747 | 17.79 / 49.91 |
| 12 | Drift | 21.233 | 46.563 | 10.446 | 17.82 / 49.88 |
| 12 | Twist | 21.201 | 46.498 | 10.432 | 17.81 / 49.86 |
| 12 | Response | 19.859 | 43.556 | 9.747 | 16.43 / 47.75 |
| 12 | Joint | 20.540 | 46.141 | 10.991 | 16.53 / 47.75 |
| 20 | Factory | 7.321 | 12.395 | 3.575 | 67.06 / 111.63 |
| 20 | Scalar | 7.213 | 12.239 | 3.575 | 19.76 / 60.44 |
| 20 | Drift | 7.752 | 13.225 | 3.930 | 19.73 / 60.43 |
| 20 | Twist | 7.741 | 13.205 | 3.921 | 19.73 / 60.44 |
| 20 | Response | 7.212 | 12.237 | 3.575 | 19.02 / 58.32 |
| 20 | Joint | 9.515 | 16.602 | 5.376 | 18.97 / 58.28 |

**The same learned correction helped under some faults and made other conditions much worse.** On 12, Joint lowered the mean across the three disturbed views from 25.218 to 22.205 m horizontal RMS relative to Scalar. Bearing p95 averaged 12.417° → 11.712°. Neither reached the required 15% reduction. On 20 both means worsened, from 9.194 to 10.519 m and from 4.597° to 5.845°. The recorded Joint endpoint on 20 was 4.36 m worse than Scalar. These are averages of per-condition metrics, with no pooling of the underlying windows.

**Response warrants a narrower question.** Relative to Scalar it lowered median 10 m distance error in all eight views. It cut the average 25 m p95 on the three disturbances on 12 from 76.00 to 65.50 mm. It also lost one successful 10 m window on each of the recorded, glare and veil conditions on 20. In unequal exposure on 20 the 25 m p95 rose from 110.34 to 114.02 mm. The improvement in typical distance has a measurable tail cost. We would use the simpler scalar as the comparison for any follow-up.

See [all 84 development and evaluation rows](comparisons.csv) for every model, including prefix support, steps above 200 mm or 1 m, 3D endpoint, local bend and angle errors between separated legs. The development rows describe the final fit on all three sections. Cross-validation scores are [reported separately](SELECTION.md).

Each 12 stream retained 2,765 intervals, including one accepted step with length error above 200 mm. All 1,442 steps of each 20 stream stayed within 200 mm. No method produced a step-length error above 1 m.

## Inference cost

On an arm64 host with Python 3.11.15 and one numerical worker, two opposite orders each covered 16,828 attempted intervals per method. The timed operation validates and copies one already estimated camera observation, applies the correction and serializes its transform to a list. Even the factory control takes this same validation path. Image matching and stereo solving are separate. Every timed output matched the corresponding sealed increment.

| Method | First median / p95 µs | Reverse median / p95 µs |
|---|---:|---:|
| Factory | 56.12 / 138.35 | 56.21 / 142.57 |
| Scalar | 56.00 / 140.61 | 56.12 / 139.55 |
| Drift | 81.90 / 200.50 | 82.17 / 210.94 |
| Twist | 83.79 / 205.78 | 83.42 / 208.66 |
| Response | 56.50 / 141.78 | 56.17 / 138.86 |
| Joint | 84.38 / 210.89 | 84.21 / 207.78 |

The slowest single operation took 44.47 ms in the Scalar arm. These are wall times on a shared host. They do not bound worst-case execution time.

| Local record | SHA-256 |
|---|---|
| Camera-only forecasts | `d7763c516d01cb66a7afc1a1cb6f1da553517fdef1b921d31b3c401d63f4d523` |
| Evaluation report, repeated | `da11cf25e5a9a431d24de1f333a352c77a5cd391ab4557a2001da7632881fd84` |
| Inference timing | `4525707323c8eb4ae91c314ed1a3da57dd10e6a547be749800bf0a11426674b3` |
| Aggregate table, repeated | `e3c6c4a85b1bbe9143c8acf194bed483e5304ab86e6d7733e8e984f08e3176af` |
