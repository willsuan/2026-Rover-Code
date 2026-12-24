# What the OpenCV setting means in these measurements

The original camera comparisons used `cv2.setNumThreads(1)`. On the Apple M4 test build of OpenCV 4.11 with GCD, the query `cv2.getNumThreads()` still returned ten. The query cannot tell how many cores were active during an operation. We retain those runs as elapsed times under load. A second experiment disables the OpenCV parallel regions with `cv2.setNumThreads(0)` and requires the reported value to be one at the start and finish. Use a new process for each timing. This setting is process-wide.

Use the paths in the [stereo study](../stereo_height/README.md), [disparity study](../single_survey/README.md) and [motion study](../visual_motion/README.md). In the same environment with the compiled extensions available, let `r` contain the original study directories and use these commands. Keep the baseline result files. Time a second pass in new directories.

```sh
export VECLIB_MAXIMUM_THREADS=1 OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 MKL_NUM_THREADS=1
python -m study_io.camera_time depth "$r" "$r/survey-time.json" "$r/depth-serial"
python -m study_io.camera_time stereo "$r" "$r/height-time.json" "$r/stereo-serial"
python -m study_io.camera_time motion "$r" "$r/lean-test.json" "$r/motion-serial"
```

The two survey paths check all timed image hashes, orders and output decisions against the original report. The motion path regenerates the same frames and checks the retained optical evidence against the archived observations. It also checks the maximum streaming errors for each drive against the earlier comparison. Read `report.json` only after a successful exit. It records the source, new measurements, requested setting and observed parallel backend. `rows.json` contains the new measurements. For more detail on workload scope and limitations see [disparity](../../tools/survey_native/RESULTS.md), [stereo](../stereo_height/RESULTS.md), [tracking](../visual_motion/FAST.md) and [camera return](../visual_motion/reacquire/FOLLOWUP.md).

## Repeat on Apple M4

OpenCV 4.11.0 GCD reported one in **all six runs** with zero requested. The archived predictions, image order and decision checks above passed both times. The settings are recorded in each report. The machine was also running simulations and fitting models, with no reserved core. These elapsed times characterize this build and workload only.

| Operation | Number per pass | Median, ms, first / second | 95th percentile, ms, first / second |
|---|---:|---:|---:|
| Tuned disparity, reference | 256 | 9.60 / 7.92 | 20.20 / 18.28 |
| Tuned disparity, native | 256 | 0.74 / 0.44 | 2.77 / 2.71 |
| Stereo matching alone | 256 | 5.42 / 5.05 | 15.34 / 13.45 |
| Agreement detector, reference | 256 | 34.71 / 33.67 | 50.96 / 48.44 |
| Agreement detector, accelerated with check | 256 | 14.21 / 15.95 | 24.79 / 26.40 |
| Full tracking, complete pair | 2,946 | 19.01 / 18.51 | 33.94 / 32.55 |
| Paired tracking, complete pair | 2,946 | 14.43 / 13.71 | 27.24 / 25.57 |
| Gyro-aided tracking, complete pair | 2,946 | 9.78 / 9.69 | 21.72 / 21.03 |

Median of paired speed ratios for tuned disparity was 14.95× and 13.63×. For the agreement detector it was 2.45× and 2.10× with one fallback each time. Each motion pass also included 354 intervals with missing images. Of the 2,946 complete intervals, gyro-aided tracking exceeded 20 ms on 213 and 197. All complete intervals finished under 100 ms in these two samples. Verify contention and sensor-to-action age separately on the onboard processor. Do not add the medians as a latency budget.
