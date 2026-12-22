# Metric camera-motion audit

Use calibrated stereo as an independent comparison during replay. The camera increment is a measurement candidate. Visual odometry, registered depth, inferred terrain and any inertial fusion supplied by the same camera can fail together. Never present them to a filter as independent evidence by default.

## Estimator

1. Track corners between left images with pyramidal Lucas–Kanade and a return check. Obtain horizontal left/right disparity in each time step with a correlation search, ambiguity rejection and a subpixel peak. Use the actual projection offset in metres-per-disparity conversion.
2. Triangulate earlier bearings, solve the current left-camera pose with RANSAC and refine its reprojection residual. The reference also needs a minimum number of agreeing current stereo observations.
3. As a second candidate, optimize relative rotation, translation and inverse depth using both times. Eliminate one scalar per feature before solving the six-parameter motion increment. Use robust image and disparity residuals. Reject insufficient coverage, behind-camera geometry, scale loss and excessive motion.
4. Each exported increment maps **current optical points into the previous camera frame**. Compose on the right to get camera poses relative to the first camera. Positive camera x goes right, y down and z forward. All units are metres, radians, pixels and integer capture intervals in microseconds.

The interval audit handles an ordered recording with a fixed stereo calibration. It cannot prove synchronization or the absence of rolling-shutter effects. It rejects holes, long acquisition gaps, stale calibration, poorly distributed support and missing scale. It does not reinitialize global position across a broken chain. Downstream consumers need frame survey, clock qualification, covariance and latency checks.

## Reproduce

Run in a clean Python 3.11 environment with NumPy 1.26.4 and headless OpenCV 4.11. Set `ROOT` to the checkout, `DATA` to the downloads and keep outputs outside the tree.

```sh
export PYTHONPATH="$ROOT/experiments"
python -m pip install -r "$ROOT/tools/rover_lab/requirements.txt" pytest
python -m pytest -q "$ROOT/experiments/stereo_odometry"
python -m stereo_odometry.perturb motion.json
python -m stereo_odometry.audit "$DATA" 22 development.json --bias-test
```

The [University of Toronto Devon Island rover traverse](https://asrl.utias.utoronto.ca/datasets/devon-island-rover-navigation/rover-traverse.html) supplies the log archive and rectified grayscale images at 512×384. Use the files listed in [devon.py](devon.py) unchanged. No images are included. The platform was a pushcart in rocky terrain. The nominal stereo baseline is about 240 mm. Use these data to challenge motion estimation. Recheck the physical CU rig separately.

The scorer composes all camera observations before loading the position reference. The only world rotation is the published orientation at the start of each subsequence. The dataset uses the negative skew term for its axis angle. Compare to the sampled topocentric camera positions, subtracting only the first position. Preserve the reported scale, turning error and losses. Record the connected prefix, terminal errors only for intact trajectories, and absolute errors of endpoint chord lengths over GPS arc-length windows inside connected segments. Overlapping windows are correlated.

Dataset paper by P. Furgale, P. Carle, J. Enright and T. D. Barfoot, [The Devon Island rover navigation dataset](https://doi.org/10.1177/0278364911433135), IJRR 2012.

### Initial stress tests

With 180 simulated pairs per condition, the adjustment reduced p95 error in camera translation from 5.20 to 1.90 mm with moderate outliers. Adding a systematic 0.25 px bias only to second-view disparity made the result worse, 1.12 to 1.18 mm. In the 433-pair development traverse both point tracking methods accepted 424/432 increments, with different rejected intervals. Both broke after about 21 m. The 95th percentile step-length error exceeded 0.15 m for both, including a case where roughly 0.75 m looked like 0.02 m. Local flow checks and a plausible pose residual cannot rule out the wrong correspondences.

### Recovery comparison

For `--budget 1150 --tracking features`, match gradient descriptors with square-rooted L1 normalization. Keep a ratio test, one observation per rounded location, and the same geometric screen. `--tracking hybrid` tries a 600-corner optical-flow path first, replacing sparse results with descriptor matches. At most one previous view's descriptors remain cached. Inputs must stay immutable over the calls. Add `--bias-test` to measure sensitivity to a 0.25 px perturbation of later disparity.

The 124.74 m development segment helped select the recovery policy. Both recoveries retained 432/432 intervals. Hybrid selected descriptors 95 times and reduced the stereo-adjusted terminal error to 5.07 m (1.56 m horizontal). Matching descriptors on every step ended 5.96 m away (2.27 m horizontal) but reduced p95 10 m window chord error from 0.164 to 0.120 m. Adding 0.25 px bias there increased final error to 7.15 m. Initial timing on a shared host was about 28 ms median / 112 ms p95 for hybrid vs 59 / 74 ms for continuous descriptors, including a separate solve per method. Extra calls and predecoded frames distinguish this from live latency. Preserve both total and local error. These results are not independent of selection.

## Independent tilt experiment

Run `python -m stereo_odometry.aiding "$DATA" development.json aided.json` on an intact camera run. For a reproducible hybrid comparison first generate `development.json` with `--tracking hybrid --budget 1150`. The audit rechecks the motion digest and interval index. Both arms interpolate orientation over the **preceding** image interval to apply only measurements already available at its end. A broken visual chain stops the aided track. Translation estimates are unchanged. The uncorrected path remains in the report.

Use the published sensor transforms and raw inclinometer pitch/roll from the dataset. Limit each tilt correction, distrust large innovations, and never derive east or north from a gravity observation. A separate diagnostic adds a sun-direction yaw correction when a near-start anchor exists. It approximates celestial rotation for a short interval with a 24 hour mean solar day about the local Earth axis at the published site latitude. This test assumes synchronized timestamps and ignores delivery jitter. The archive supplies a sun sensor and inclinometer. The CU camera's IMU, bias, frame transform and vibration coupling need their own study.

On the development subsequence the selective stereo estimate finished 5.07 m from the reference (4.82 m vertical). Independent tilt reduced that to 1.36 m. Adding the sun direction raised it to 1.51 m. Continuous descriptors produced 5.96, 1.35 and 1.17 m respectively. The choice to use hybrid stereo with independent tilt as the main comparison precedes the adjacent-sequence audit. A repeat from the same traverse is a limited check of generalization.

### Adjacent subsequence and the opening pause

```sh
python -m stereo_odometry.audit "$DATA" 21 traverse.json --tracking hybrid --budget 1150
python -m stereo_odometry.aiding "$DATA" traverse.json traverse-aided.json
python -m stereo_odometry.section "$DATA" traverse.json section.json
```

The first two commands preserve the original evaluation. All three trackers accepted 850 of 853 intervals in the 854-pair sequence. The three excluded gaps lasted 73.234, 32.313 and 6.609 seconds. The accepted path relative to the published start breaks at the very first interval. **There is no full-traverse endpoint score.** The 95th percentile absolute error in 10 m window chord length on connected segments was 0.170 m for hybrid stereo vs 0.114 m using descriptors continuously.

The third command is a secondary analysis added after seeing the gaps. It keeps only the 850 uninterrupted increments between frames 48125 and 48975. It registers the starting orientation to 48124 using only stereo matches (523/526 inliers, 11 image bins, 0.159 px p95 residual). It discards the translation across the gap and sets the new origin to frame 48125. No GPS-derived heading, trajectory fit or recovered motion across the pause enters the result. As always, GPS displacements are used only for evaluation.

| 170.40 m section, hybrid stereo | 3D endpoint error | Horizontal endpoint error |
| --- | ---: | ---: |
| Images | 5.96 m | 3.67 m |
| Images + tilt | 3.83 m | 3.77 m |
| Images + tilt and recorded sun | 2.06 m | 1.93 m |

Tilt improved vertical drift while slightly worsening the horizontal result. Solar aiding is a dataset diagnostic with a different instrument suite. The terrain, weather, calibration and sequences are correlated. None establishes a self-contained arrival solution. Keep local motion, absolute fixes, target observations and independent rest evidence separate.

### Recheck the saved comparisons

```sh
python -m stereo_odometry.review "$RESULTS/devon-hybrid.json" "$RESULTS/devon-hybrid-aid.json"
python -m stereo_odometry.review "$RESULTS/traverse-hybrid.json" "$RESULTS/traverse-hybrid-section.json" --source "$ARCHIVES"
```

With the optional source directory, the original log archive is hashed and its surveyed positions, start attitude and exposure timestamps must match. The review alone needs no images. It recomputes coverage, window and endpoint metrics, verifies that the secondary section preserves the original vision stream and requires all three gaps on the complete recording. Timing is excluded from the motion digest and assessed separately in reported totals. A receipt cannot establish that raw images or tilt/sun measurements were processed correctly. Rerun the estimators on the pinned archives for that check.
