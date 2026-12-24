# Does targeting low-progress drives help?

[Design](PROTOCOL.md) · [Reproduction](README.md) · [Single-pass review](../../tools/rover_lab/low_progress.md)

**Use targeted sampling for the next camera observer comparison.** On the 256 untouched difficult drives, the two-camera reader trained with 512 targeted examples reduced five-second endpoint error by 19.88 mm relative to the same number of random examples. The 95% interval for targeted minus random was −24.00 to −16.12 mm. Errors fell on 210 drives and grew on 46. On 256 uniformly sampled rough drives the change was −0.20 mm (−1.20 to +0.79). The ordinary set improved by 0.41 mm (−0.56 to −0.26).

The extra search required 32,768 five-second physics simulations across eight cohorts, including development and evaluation. The number of extra training renders, optimizer updates and input dimensions matched within each sensor comparison. The additional loss on the worst fifth of each batch did not improve the primary mean. This is a finding about synthetic data selection, independent of any benefit from deploying a learned predictor.

## Tracking error in mm

Each entry is **mean / p95** of the displacement error at the end of five seconds. Scores average the four appearances of each rough drive first and average errors across three training initializations for each recipe. Ordinary drives have one appearance. The last row is a single preselected checkpoint. The last column counts difficult drives with at least one appearance exceeding 200 mm, after averaging errors over seeds where applicable.

| Reader | Selected 256 | Random 256 | Ordinary 512 | Selected with large miss |
|---|---:|---:|---:|---:|
| Floor geometry with command fallback | 61.4 / 197.7 | 75.2 / 305.0 | 20.0 / 60.9 | 27 |
| Prior stereo | 116.7 / 260.0 | 45.7 / 94.6 | 10.1 / 22.8 | 156 |
| Prior one-camera model | 168.6 / 585.7 | 40.3 / 97.5 | 15.1 / 42.4 | 126 |
| One camera, random | 88.0 / 232.2 | 39.0 / 101.6 | 15.7 / 44.5 | 72 |
| One camera, targeted | 44.1 / 122.7 | 39.9 / 111.5 | 15.5 / 44.2 | 20 |
| One camera, targeted tail loss | 45.4 / 126.3 | 38.6 / 103.5 | 16.3 / 43.5 | 18 |
| Prior dual model | 72.0 / 197.5 | 26.4 / 69.5 | 9.0 / 19.2 | 69 |
| Dual, random | 49.1 / 144.1 | 24.9 / 55.9 | 9.4 / 20.2 | 36 |
| Dual, targeted | 29.2 / 55.9 | 24.7 / 60.8 | 9.0 / 19.6 | 6 |
| Dual, targeted tail loss | 30.0 / 62.3 | 25.0 / 58.8 | 9.6 / 20.7 | 5 |
| Selected dual 356044 | 29.4 / 56.0 | 24.9 / 61.2 | 8.9 / 19.3 | 7 |

The dual targeted advantage over random was 17.76, 17.91 and 23.98 mm for seeds 356044, 356045 and 356046. Single-checkpoint worst individual errors were 530.3 mm on the difficult set, 261.4 mm on random rough drives and 100.5 mm on ordinary drives. The targeted recipe increased the p95 on random rough ground and made one more large miss than the random recipe. This matters when selecting a field test.

## Can we tell when it missed?

The deployment candidate was selected on development scores. Whole-drive calibration uses the worst error-to-scale ratio across four appearances of each calibration drive, with separate ranks for the two sampling groups and the larger cutoff for all drives. On the difficult test set, pooling exposures covered 990/1,024 individual presentations but only 223/256 entire drives. The grouped cutoff covered 253/256 entire drives at a mean radius of 130 mm. Only 220 of 1,024 predictions had a radius of at most 80 mm. None of those missed by more than 80 mm.

On random rough drives, whole-drive coverage rose from 224/256 to 250/256. The mean grouped radius was 111 mm. On the 512 ordinary drives it was 43 mm, with 509 covered. One of the 511 ordinary predictions with a radius at most 80 mm exceeded 80 mm of error. Even the conservative calibration leaves errors.

| Additional change on selected drives | Prior dual mean | Selected dual mean |
|---|---:|---:|
| Missing interval sequence | 106.4 mm | 98.8 mm |
| Hidden 50 mm height change | 20.0 mm | 16.5 mm |
| Hidden 0.045 rad tilt change | 44.8 mm | 40.4 mm |
| Entire image sequence missing | 666.5 mm | 666.5 mm |

The last row is the command and gyro fallback. When both image measurements are unavailable the new observer has zero learned velocity correction. This is still a model of the past. The [future response experiment](../progress_response/RESULTS.md) measures a different error.

## Artifacts

* Development selection `d41fe429d6d57478d07d1c3237d461fdc4588c954ec918b30bf5658cc1a4728b`
* Separate calibration `b9c8f6b99c8a828fd3761d88f64192de497ce267cd61806f6a3d514188596070`
* Per-presentation scores `52bda9ab447cedd1c253ea47c91836081ac488dd94db40f6a53de73bd1c72505`
* Summary `211cdede66135df36d909bdda9fda9c273e95c58fa1c10bc2a1e859240b0eb7a`
