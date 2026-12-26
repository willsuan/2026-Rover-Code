# Reuse a camera observation within one review

The original [camera-only release](../arm_direct/) can prepare the same calibrated pair again after choosing a grip. This implementation keeps the pair and its successful color hazard map only for the current review. It computes just the comparison head used for the color decision. The issued fitted readers, marker, clearance tests and output contract stay the same.

[Comparison protocol](PROTOCOL.md) · [Results](RESULTS.md)

## Compare one review

Use CPython 3.11 at the repository root.

```sh
python -m pip install -r experiments/active_grasp/requirements.txt
export PYTHONPATH="$PWD/experiments:$PWD/ros2_ws/src/rover_replay:$PWD/ros2_ws/src/perception"
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 VECLIB_MAXIMUM_THREADS=1
r="$(mktemp -d)"
python -m grasp_revisit.recording fixture "$r/capture" --case empty --style clear --seed 1283102000
python -m arm_direct.reader "$r/capture" "$r/reference.json" --marker-mm -3 5
python -m camera_runtime.reader "$r/capture" "$r/reference.json" --marker-mm -3 5 --verify
```

The last command compares the complete output of the new path against the original file. Without `--verify`, use an unused output path. Recorded inputs follow the [same stationary RGB-D contract](../arm_direct/README.md#try-the-reader). Position, orientation, assumed geometry and uncertainty have the [same meaning](../arm_direct/README.md#interpret-the-output). All outputs remain offline diagnostics with `approval=false`.

From Python, load one `arm_direct.estimate.Readers` object and call `camera_runtime.reader.observe(spec, rgb, depth, readers)` per capture. The returned scene has the original interface. Never reuse a `Request` between reviews or alter capture buffers during a review. A map can be reused only when the exposure count, paired raw bytes, viewing geometry and measured handle basis agree within the same call. Its only valid map key is `color`. To inspect the other heads use the reference implementation.

## Recreate the comparison

```sh
python -m pytest -q experiments/camera_runtime
python -m camera_runtime.study "$r"
python -m camera_runtime.study "$r" --verify
manifest="$PWD/experiments/camera_runtime/SHA256SUMS"
(cd "$r" && shasum -a 256 -c "$manifest")
```

For the reduced test use `--pilot` on both study commands and skip the full report checksum. `report.json` contains the input identity, observed grip, bank, pose hypotheses and digests of each numeric array and complete release decision set. The comparison raises on any changed array byte, outcome, pose, command or forecast. `timing.json` is separate because host load varies. Verification recomputes all observations and comparisons without benchmarking the clock.

A match on these inputs cannot rule out differences in other scenes or changes to an upstream reader. Keep the equivalence study with any update to the sensor or learned models. The fast path seeks the same decisions, with all original limitations on precision, contacts and release confirmation.
