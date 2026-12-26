# Inspect a reconstructed surface from a new camera

This [independent test](PROTOCOL.md) reconstructs a measured stereo clip, places six cameras to the side of the path and checks each visible surface against an independent rendering. It asks whether a point in an attractive reconstruction deserves to be shown. A 3D point can look plausible from its original camera while floating in space from a new angle.

The map uses **the completed clip**. The [causal image predictor](../README.md), [procedural camera classifier](../PROCEDURAL.md) and [recorded cart](../RESULTS.md) have separate jobs and data. None supplies the scores here. All imagery in this study comes from the original procedural terrain.

The [held comparison](RESULTS.md) measures wrong accepted hits, including where no source eye had matching visibility. To reproduce the illustrative contrast, run the demonstration export below and inspect query indices **27** and **35**. View 27 highlights withheld surfaces. View 35 shows a convincing close outcrop with substantial depth error.

The [view-dependent follow-up](views/README.md) keeps these original scores and masks intact. It checks whether trust changes across a disk and separates a fresh simulated comparison from a past-only recorded-camera diagnostic.

The [close-surface follow-up](consensus/README.md) revisits the original per-frame observations. Every method must keep the same projected support. View 35 shows where a robust estimate recovers more of the rock than a fitted mixture.

The [visibility comparison](visibility/README.md) asks whether the source cameras observed the space between a requested camera and a proposed surface. It includes matched test examples and an independent ray check.

## Reproduce

Run from the repository root in the [offline environment](../../../tools/offline/README.md). Use a C++17 compiler, CMake, pybind11, Python 3.11, NumPy, OpenCV and CPU PyTorch. The module here is separate from [the camera accelerator](../cpu/README.md). No recorded images or outside assets are needed.

```bash
export PYTHONPATH="$PWD/experiments:$PWD/ros2_ws/src/rover_replay"
export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1 VECLIB_MAXIMUM_THREADS=1
s="$(mktemp -d)"
cmake -S experiments/stereo_mapping/surfaces -B "$s/build" -DCMAKE_BUILD_TYPE=Release \
  -DPython_EXECUTABLE="$(command -v python)" -Dpybind11_DIR="$(python -m pybind11 --cmakedir)"
cmake --build "$s/build" --parallel 1
export PYTHONPATH="$s/build:$PYTHONPATH"
python -m pytest -q -p no:cacheprovider experiments/stereo_mapping/surfaces
python -m stereo_mapping.surfaces.fit "$s"
python -m stereo_mapping.surfaces.compare "$s"
```

The fit saves numeric weights, sample counts, training identities, selection history and source digests. Comparison checks the frozen identities and writes one evidence file per site. The decision file lists their hashes and applies the registered rule. Repeat in a fresh directory.

For the illustrative score overlay, choose the 84-frame demo directory from the [procedural walkthrough](../README.md). The short example below also shows how to make it from scratch without a camera predictor. Use only one of these map sources.

```bash
python -m stereo_mapping.demo "$s/quarry" --quarry
python -m stereo_mapping.surfaces.illustrate "$s" "$s/quarry" "$s/demo"
```

## How the comparison works

1. **Reconstruct the clip.** Measure reciprocal stereo, estimate camera motion and carry filtered disparity forward. Merge oriented samples in 4 cm voxels. The [same map builder](../cloud.py) serves both kinds of procedural demonstration. Reconstructing the clip never uses the true poses or depths.
2. **Check the surface against the completed measurements.** The [native scan](surfaces.cpp) projects each point into all estimated source cameras. At the nearest image sample a disparity difference within 6% of projected disparity, clamped to 0.35–1 px, counts as agreement. A closer measured surface may occlude the point. A farther measurement contradicts the proposed foreground. Missing depth casts no vote.
3. **Estimate reliability.** The raw control ranks by cloud confidence. The geometric control ranks by `sqrt(confidence) × (support + 0.5) / (1 + support + 4 × contradictions)`, summing measured stereo weights for agreements and contradictions. Both [learned models](reliability.py) use the same 19 cues, including agreement, weighted votes, camera coverage, support span, appearance residuals, parallax, incidence and local depth edges. Fit a logistic regression with ridge penalty and a two-layer 24-unit ReLU network with binary cross-entropy. Select the lower validation Brier score. The output is one score per disk before choosing any query viewpoint.
4. **Render the query.** Project an enclosing bound for each oriented disk, intersect each enclosed pixel-centre ray with its plane, check the radial distance and retain the nearest front-facing surface. At equal retention, reject all but the requested count of top-ranked **pixels** in each view. A rejected foreground leaves the pixel empty even when other disks projected behind it.
5. **Reveal the target.** An independent raycaster supplies true color and disparity for each displaced camera. The [scoring pass](compare.py) compares the actual predicted intersection to that surface. It also marks finite target pixels without matching source visibility using the reference poses and disparities of both eyes. This diagnostic cannot be used to decide what the model accepts.

The truth pass can disagree near silhouettes because a pixel covers a finite footprint and the terrain renderer samples a grid. What counts as unseen depends on the camera spacing, field of view and [depth tolerances](PROTOCOL.md). A hole can reflect legitimate disocclusion, a weak stereo measurement, a sparse map, or a poor pose. A single confidence threshold cannot distinguish all of them.

## Display files

The optional illustration refuses any cloud or color array that differs byte-for-byte from its own deterministic reconstruction of the full demonstration. Read `demo/surfaces.json` with the [original scene](../SCENE.md). Check the two SHA-256 values before applying scores.

* `score.f32` has one little-endian float32 in original cloud row order. It holds the selected estimate of disk reliability. `vote.f32` has the same layout and holds the geometric ranking control. Neither changes positions or measured depth.
* Each query includes the reference camera pose relative to the map's first left camera, the lateral offset, PNG filenames and counts. `render_rgb` is the reconstructed nearest-disk view. `reference_rgb` is an independent rendering. Missing display pixels are black. Interpret `disparity` and `reference_disparity` as unsigned 16-bit values divided by 256.
* White indicates a positive mask. `support` marks all nearest hits. `failure` is a wrong hit. `unseen` marks finite reference surfaces without a matching sample in any original camera. These last two masks use the answer and are for inspection only.
* `raw70`, `vote70` and `learned70` retain the same number of hits. `raw30` uses the original display confidence threshold 0.30. `learned95` uses the unrounded learned score threshold 0.95. The separate `score` PNG rounds scores multiplied by 255.

Use the full 84-frame 2027 demonstration for illustrations only. The held sites each use 48 input pairs. A visual filter applied to the completed map cannot justify claims about what a rover could see at a particular earlier instant.
