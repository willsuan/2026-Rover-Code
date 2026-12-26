# A faster stereo tool search that keeps the original ambiguity check

The [receiving-camera reviewer](../optical_release/README.md) searches a known grip, stem and tool head in left, right and combined depth maps. A weak match, competing location, occluded tool or disagreement between the individual eyes can withhold confirmation. The competing location also influences the reported uncertainty. Losing that runner-up can change a decision even when the best pose is identical.

[Protocol](PROTOCOL.md) · [Numerical and timing results](RESULTS.md) · [Search](search.py) · [Independent audit](audit.py)

## Try the same capture both ways

Use CPython 3.11 and the same pinned environment as the [earlier search](../pose_runtime/README.md). From the repository root, keep one CPU thread.

```sh
python -m pip install -r experiments/active_grasp/requirements.txt
export PYTHONPATH="$PWD/experiments:$PWD/ros2_ws/src/rover_replay:$PWD/ros2_ws/src/perception"
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 VECLIB_MAXIMUM_THREADS=1
q="$(mktemp -d)"
python -m optical_release.fixture "$q/example"
for k in settled pulse
do
  clip="$q/example/$k"
  python -m optical_release.reader "$clip" "$q/$k.json" --marker-mm 5 -3
  python -m pair_runtime.reader "$clip" "$q/$k.json" --marker-mm 5 -3 --verify
  python -m pair_runtime.reader "$clip" "$q/$k.json" --marker-mm 5 -3 --maps --verify
  python -m pair_runtime.audit "$clip" "$q/$k-angles.json" --marker-mm 5 -3
done
```

Both verification calls compare the complete original file, including ambiguity, confidence radius and gripper state. Remove `--verify` and choose a new file to save a measurement. The optional `--maps` flag enables the existing interpolation cache. The [input contract](../optical_release/README.md) and refusal rules are unchanged. Recorded data receive no synthetic radius. This is an offline diagnostic. Its output always carries `approval=false`.

For repeated reads, prepare `pose_runtime.rotation.Bank.build(cache=False)` once or choose `cache=True` to keep the interpolation maps. Call `pair_runtime.reader.review(folder, marker_mm, bank)` on each folder. Only the geometry bank is reusable. A fresh search is created for each stereo burst.

## What is discarded?

1. Keep the independent eye searches unchanged. If either eye lacks a coarse search, keep the normal exhaustive behavior.
2. For each of 90 angles and 3,249 positions, average the two eye scores to estimate the combined score. Those estimates have rounding error. Recompute the leading angle from the original combined image with the earlier [prefix arithmetic](../pose_runtime/rotation.py).
3. Find pairs of positions on that exact grid 18 mm apart axially or about 16.97 mm apart diagonally. Take the largest of the lower scores in each pair. Call this value `L`.
4. The original ambiguity check excludes an open disk of radius 8 mm around the final refined estimate. Two positions more than 16 mm apart cannot both be inside that disk. This makes `L` a lower bound on both the best coarse score and the best admissible alternate, independent of the refined heading or position.
5. Discard a rotation only if its estimated maximum plus the numerical allowance is **strictly below** `L`. Recompute every retained rotation exactly. Keep the original angle order and tie rules. Use the existing fine search, subpixel interpolation, full alternate-distance check, edge estimator and all rejection thresholds.

No marker, arm feedback, fit from a different scene, scene label or simulator pose enters the reduction. A nearly flat score surface can retain every rotation and cost extra work.

## Numerical assumption

The geometric bound is exact. The score envelope depends on the interpolation and prefix arithmetic. The assumption is that the absolute difference between an estimated and a fully evaluated score never exceeds 0.05. This is an absolute allowance on a normalized score, unrelated to a 5% probability or a physical tolerance.

A scale calculation motivates the allowance. A valid signal is bounded by 1.001 in absolute value. A 296 × 224 prefix covers at most 66,304 pixels. With unit roundoff `u = 2^-24`, even 1,024 rounded operations along a summation path would give `1024u / (1 - 1024u)` about 0.0000611. Multiplying by the absolute input sum gives about 4.1 intensity units per prefix. Four corners, total template weight 2.2 and normalization by 2823.3125 give about 0.013 per evaluation. Comparing the fused score to the mean of two eye scores roughly doubles that budget. The additional allowance covers the expected small interpolation and arithmetic errors. This estimate assumes common nonnegative linear interpolation and a short prefix-summation path. It is not a universal proof about every OpenCV implementation.

The optimized path checks the tested NumPy and OpenCV version strings, map type, amplitude, exact image relationship, resolution and template scale. It reruns the full prefix search if a retained score exceeds the allowance. It cannot detect a violation confined to a skipped rotation during the fast call. Use the separate audit after changing builds, devices, camera processing or geometry. The exhaustive [original reader](../optical_release/reader.py) remains available.

## Read a score trace

`pair_runtime.audit` runs the full 301 × 301 arithmetic separately and checks every discarded position. In the angle file, `angles_deg`, `estimated_max`, `upper`, `audited_max` and `kept` share the same 90 indices. `reduction.seed` identifies the first exact rotation. `reduction.winner` identifies the original winning coarse rotation. `reduction.lower` is the horizontal cutoff. `witnesses` under `angles` contains the two exact translations in receiver millimetres that justify it. The fully audited curve can be plotted after the run. The fast call never obtains discarded scores. When a view is unavailable the record can have no reduction or angle trace.

## Repeat the full comparison

Use a completed [static study](../static_witness/README.md#run-locally) in `r`. The pilot takes its separate static pilot directory and model with `--pilot --model "$r/model.json"`. Use a new output directory for each study.

```sh
python -m pytest -q experiments/pair_runtime
python -m pair_runtime.study "$r" "$q"
python -m pair_runtime.study "$r" "$q" --verify
manifest="$PWD/experiments/pair_runtime/SHA256SUMS"
(cd "$q" && shasum -a 256 -c "$manifest")
```

The [comparison](study.py) reconstructs the archived transfers and nominal depth bytes. It reuses the original optical profile, as in the prior observer, and compares raw optical reviews before any external reference correction. This isolates the measurement computation. It cannot show that the profile transfers to new sensors or that registrations are correct. The deterministic report binds each input, prior physical record, complete review and full score arrays. The separate timing file retains interleaved CPU and wall samples. Verification repeats the numerical work without replacing earlier clocks.
