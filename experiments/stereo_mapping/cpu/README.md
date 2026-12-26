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
