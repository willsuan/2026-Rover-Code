# Repeat one prediction with a native CPU implementation

The optional C++17 module accelerates calibrated image transport, epipolar matching and the chosen temporal filter. It leaves stereo measurement, optical flow, pose checks and map updates in the original implementation. [The primary comparison](../SELECTION.md) uses the Python path throughout.

## What changed

* Forward projection stores each surviving point once, finds the closest supported surface and accumulates weighted depth in double precision. The two depth maps still use float32 and the original occlusion and coverage decisions.
* The inverse sweep uses OpenCV's 1/32-pixel linear interpolation grid. It computes correspondence evidence at the three disparities against both prior cameras, blurs their costs and availability separately, and packs the 24 cues in raster order. OpenCV still supplies the local image moments.
* The learned network runs in 1,024-ray tiles with fixed-width layers and independent output lanes. The portable implementation is available on every build. On macOS, `--accelerate` selects matrix products and vector exponential and hyperbolic tangent functions from Accelerate. It requires no GPU. Do not change precision, model shape or input order.

This experiment accepts one rectified grayscale camera profile at a time, with images between 128 × 80 and 1,024 × 768. Use contiguous image and float32 arrays. The native module has no loader for model files. Both engines take the same validated numeric bundle.

## Frozen parity and timing checks

Use the saved primary outputs from sections 20 and 12. The development check uses analytical fixtures, the trained model on sampled validation descriptors and brief runs from section 22. Choose Accelerate on the test Mac before timing the held replays. The portable path runs the same fixture checks. Only a backend actually timed has a measured speed claim.

For every transition, both engines receive the same immutable stereo history and new left image. Finish both predictions before admitting the new right image. Alternate execution in a repeating ABBA order. Reverse that order for the two independent stereo updates. Require identical input indices, capture boundaries, decisions, poses, left and right depth fields, weights, support masks and updated histories. After a refusal reset both paths. Include only successful matched predictions in timing summaries and retain the refusal count in the primary report.

The reference must reproduce the saved frame error within 1e−8 gray levels. Permit at most 0.001 per-pixel change to intensity or predicted error scale, at most 0.00002 change in frame mean absolute error, and no change larger than one rounded grayscale unit. Reject the speed comparison if more than one in 10,000 pixels changes after rounding. Timing measurements cannot override these checks.

Measure wall time and process CPU time, including each frame's first inference, allocations, forward pose, reprojection, feature extraction, image synthesis and explicit support. Also time each independent stereo update. Combined times are the sums of those two stages. Exclude loading models and recordings, archive verification, parity checks and report writing. Report both median and 95th percentile. A busy host and other work can change observed latency. CPU means time used by this process, and wall time includes scheduling delays.

## Reproduce

Use the same environment and `d`, `r` as [the primary experiment](../README.md). Build separately from the full offline suite.

```bash
export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1 VECLIB_MAXIMUM_THREADS=1
cmake -S experiments/stereo_mapping/cpu -B "$r/cpu" -DCMAKE_BUILD_TYPE=Release \
  -DPython_EXECUTABLE="$(command -v python)" -Dpybind11_DIR="$(python -m pybind11 --cmakedir)"
cmake --build "$r/cpu" --parallel 1
export PYTHONPATH="$r/cpu:$PYTHONPATH"
python -m stereo_mapping.cpu.verify
python -m stereo_mapping.cpu.verify --model "$r/model.json"
for s in 20 12
do
  python -m stereo_mapping.cpu.benchmark "$d" "$r/model.json" \
    "$r/held$s/measurements.json" "$r/speed$s" --accelerate
done
```

For the portable backend, omit `--accelerate` and use a separate output directory. The runner writes the model, primary evidence and compiled-module digests with the numerical differences. Timings have a separate file. Rerun with a new directory.

## Secondary pose check

Save each agreed previous-from-current camera transform outside the timed region. After sealing the replay, run a separate retrospective survey on sections 20 and 12. The [shared odometry scorer](../../stereo_odometry/audit.py) uses the provided initial orientation and surveyed position differences. Report horizontal terminal error when uninterrupted and the median and 95th percentile of absolute chord-length error over windows spanning at least 10 m of surveyed travel. No window may bridge a gap. The windows overlap. This is a secondary check of the shared motion estimator. No image predictor can change these poses.

```bash
for s in 20 12
do
  python -m stereo_mapping.position "$d" "$r/held$s/measurements.json" \
    "$r/speed$s/roundoff.json" "$r/speed$s/position.json"
done
```

## Paired measurements

The serial C++17 path with Accelerate met every numerical check on both recorded routes. **Median prediction CPU time fell from 133.3 to 60.6 ms and from 130.9 to 62.7 ms.** The gain including the unchanged measured stereo update was smaller, about 1.61× and 1.56×. These are ratios of the paired medians.

The run used an arm64 Mac, Apple Clang 21 Release, Python 3.11.15, OpenCV 4.11.0 with one reported thread and NumPy 1.26.4. The four thread limits above were set to one. Other work was running on the host. Each cell lists **median / 95th percentile** in milliseconds. Prediction includes allocation and the image and scale rasters. Combined adds a fresh measured stereo update.

| Route | Clock | Reference prediction | Native prediction | Reference combined | Native combined |
| --- | --- | ---: | ---: | ---: | ---: |
| 20 | Process CPU | 133.3 / 153.7 | 60.6 / 76.0 | 192.2 / 214.3 | 119.6 / 138.4 |
| 20 | Wall | 221.9 / 308.8 | 101.6 / 152.5 | 319.6 / 436.0 | 200.5 / 274.8 |
| 12 | Process CPU | 130.9 / 163.3 | 62.7 / 78.2 | 190.3 / 228.7 | 122.1 / 142.9 |
| 12 | Wall | 184.9 / 288.1 | 87.3 / 141.0 | 268.9 / 403.2 | 171.4 / 258.7 |

Prediction took less CPU on all 4,202 accepted trials. Wall time improved on 1,441 of 1,442 and 2,745 of 2,760. The median paired reductions were 72.9 and 68.7 ms of CPU, 121.4 and 95.7 ms of wall time. Both engines refused the same five other transitions. Do not treat a laptop timing on accepted frames as an onboard deadline guarantee.

| Stage, median process CPU (ms) | 20 reference | 20 native | 12 reference | 12 native |
| --- | ---: | ---: | ---: | ---: |
| Estimate pose | 23.61 | 24.03 | 28.29 | 28.06 |
| Project two depth fields | 23.52 | 8.69 | 22.13 | 8.08 |
| Construct the ray descriptors | 38.29 | 13.72 | 36.68 | 12.94 |
| Filter and write both rasters | 47.28 | 14.08 | 43.96 | 13.11 |
| Update from measured stereo | 58.78 | 59.14 | 59.47 | 59.47 |

Pose and stereo update run unchanged. The measured update now takes nearly as much CPU as the entire optimized prediction. Stage medians need not sum to the combined median.

### Numerical differences

Both runs reproduced the original frame errors with the reference engine. The native path retained exactly the same camera transforms, inlier counts, support masks, depth fields, weights and next histories. Across **826,146,816 pixels**, just **212** changed after display rounding, all by one gray level.

| Difference | 20 | 12 |
| --- | ---: | ---: |
| Largest intensity change | 0.00004578 | 0.00004578 |
| Largest estimated error scale change | 0.00006866 | 0.00003433 |
| Largest change in frame MAE | 1.58 × 10⁻⁸ | 1.82 × 10⁻⁸ |
| Changed display bytes / pixels | 73 / 283,508,736 | 139 / 542,638,080 |

### Independent position survey

The shared camera motion estimate can drift over long paths. The two columns at right give absolute **chord length** errors in windows spanning at least 10 m of surveyed path. A chord check is insensitive to a wrong heading.

| Route | Survey path | Continuous 10 m windows | Median | 95th percentile |
| --- | ---: | ---: | ---: | ---: |
| 20 | 290.63 m | 1,220 / 1,220 | 0.133 m | 0.186 m |
| 12 | 557.10 m | 2,463 / 2,714 | 0.079 m | 0.135 m |

The section 20 endpoint was **13.76 m** off horizontally and **27.77 m** off in 3D. Five tracking losses on section 12 prevented an end-to-end estimate. Windows that cross a break are omitted from the distance comparison and retained in the possible count. Both results caution against using a convincing image as evidence of global localization.
