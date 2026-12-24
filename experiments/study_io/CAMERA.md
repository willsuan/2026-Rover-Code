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
