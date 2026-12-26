# Prepare stationary depth before release

This module runs the [original static-depth reviewer](../static_witness/README.md) on the same two 160 × 160 sensors. It changes when the source view is processed and how the numerical work executes. It uses the issued synthetic model, prior telemetry checks, registration rules, uncertain endpoint fit and refusal policy. It does not require a wider field of view.

[Execution criteria](PROTOCOL.md) · [Exact audit and CPU measurements](RESULTS.md)

## Check one pair

Use the repository root and the same CPython 3.11 environment as the [original experiment](../static_witness/README.md). If the original single example is already available in `r`, omit its regeneration and retain the same folder.

```sh
export PYTHONPATH="$PWD/experiments:$PWD/ros2_ws/src/rover_replay:$PWD/ros2_ws/src/perception"
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 VECLIB_MAXIMUM_THREADS=1
r="$(mktemp -d)"
python -m static_witness.demo "$r/one" --standalone --index 168 --conditions common moved
clip="$r/one/static-matched-168-selected"
x=-5.648961377207909
y=5.7519228350719755
python -m static_witness.single "$clip-common" "$r/fast.json" --before "$clip-before" --marker-mm "$x" "$y"
python -m surface_runtime.reader "$clip-common" "$r/fast.json" --before "$clip-before" --marker-mm "$x" "$y" --verify
python -m surface_runtime.reader "$clip-common" "$r/fast.json" --before "$clip-before" --marker-mm "$x" "$y" --cold --verify
```

Both optimized outputs use the original single-observer schema. Here the two `--verify` calls compare the complete output bytes to the earlier implementation. Remove that flag and use a new output path to write a new result. The single reader supports `--policy learned`, `geometry`, `strict_learned` and `strict_geometry`. The learned mismatch veto is the measured primary policy.

## Execution choices

* **Original** generates the two point sets once an admitted transform triggers the comparison.
* **Cached original** uses the original earlier point set, with the same original code still computing the new one and comparing them. This controls for the benefit of moving computation earlier.
* **Cold** waits for an admitted correction larger than 1 mm, then prepares both inputs using the optimized arithmetic.
* **Prepared** constructs a source record before the terminal observation. It includes checked camera geometry, their per-pixel plane maps, the earlier elevated points and a contiguous copy of their coordinate axes. The post-release cost excludes this setup. **Charged** adds the full setup time back to each applicable measurement.

A precomputed observation must belong to the same source record and camera pair. The [standalone reader](reader.py) uses the original capture and timestamp checks. It checks the source receipt a second time against the receiving packet. A missing source is represented explicitly. A stored map cannot replace a missing input. The warmed path validates its earlier frames eagerly. A malformed earlier record can therefore fail before the new image arrives.

The [numerical implementation](depth.py) preserves the float32 range conversion to millimetres followed by double-precision projection. It normalizes missing ranges for duplicate detection, uses the same exact median on private temporary arrays and accumulates height in the original exposure order. The directional distances use 64-row blocks of x and y differences. Each transformed cloud is reused across same-eye and cross-eye comparisons. No approximate nearest-neighbor search, low-precision model or changed support threshold is involved.

## Recheck all starts

Use a completed [original static trial](../static_witness/README.md#run-locally) in `r`. The complete audit is a full simulation replay. It is much slower than processing the exported images alone.

```sh
python -m pytest -q experiments/surface_runtime
q="$(mktemp -d)"
python -m surface_runtime.audit "$r" "$q"
python -m surface_runtime.audit "$r" "$q" --summarize
python -m surface_runtime.usage "$q"
python -m surface_runtime.bench "$r/demo" "$q/observer.json"
```

The [audit](audit.py) regenerates the original transfer and camera log before testing the optimized computation. It compares measured point arrays byte for byte, including the unfiltered crop. It also compares the scalar statistics, measured overlap and final accepted optical evidence. Timings are checked against the same expected observation in every measured call.

Use `--summarize` to recheck the archive and its recorded timing summaries without rerunning simulation. A full `--verify` regenerates the measurements and compares their deterministic records. It retains the previous timing samples. A fresh audit folder measures new timings. Interrupted runs resume by completed blocks.

After verification, `surface_runtime.usage` reports the mean CPU cost per observed release in each condition. An inactive check adds zero post-release time. The charged column still includes source preparation whenever a source is provided. It omits previous holds that produced no release observation. These figures describe the stationary-depth operation alone.

For a software pilot use the earlier static pilot archive with `--pilot --model "$p/model.json"` on the audit and benchmark. The benchmark also accepts `--quick`. All results describe synthetic evidence under a fixed observation model. No branch moves hardware.

Check the deterministic full [audit receipt](SHA256SUMS) after running the study. The wall and CPU clocks are specific to the measured run.

```sh
manifest="$PWD/experiments/surface_runtime/SHA256SUMS"
(cd "$q" && shasum -a 256 -c "$manifest")
```
