# Reuse geometry in the receiving-camera search

The [registered comparison](PROTOCOL.md) measures three implementations of the same post-release handle detector. The original [pose search](../optical_release/pose.py) is the reference. The two alternatives retain its full angle and translation search and the original uncertainty gates. [Held measurements](RESULTS.md) cover every available nominal burst and independent stress checks.

## Use the reader

Run from the repository root with CPython 3.11.

```sh
python -m pip install -r experiments/active_grasp/requirements.txt
export PYTHONPATH="$PWD/experiments:$PWD/ros2_ws/src/rover_replay:$PWD/ros2_ws/src/perception"
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 VECLIB_MAXIMUM_THREADS=1
r="$(mktemp -d)"
python -m optical_release.fixture "$r/example"
python -m optical_release.reader "$r/example/settled" "$r/check.json" --marker-mm 5 -3
python -m pose_runtime.reader "$r/example/settled" "$r/check.json" --marker-mm 5 -3 --verify
python -m pose_runtime.reader "$r/example/settled" "$r/check.json" --marker-mm 5 -3 --maps --verify
```

The two checks compare complete serialized measurements against the original. The [recording contract](../optical_release/README.md) and goal are unchanged. A synthetic file can use the original simulation radius. A recorded file receives no synthetic radius. All outputs are offline diagnostics with `approval=false`.

For repeated use, create one `pose_runtime.rotation.Bank.build(cache=False)` for the prefix implementation or use `cache=True` to prepare coarse-angle interpolation. Pass that bank to `pose_runtime.reader.review(folder, marker_mm, bank)` for each new burst. Only geometry is reusable. The template remains fixed at the previous dimensions. Run the tests and equivalence comparison on each new OpenCV build. Exact agreement on a single host provides no portability guarantee.

## Why preserve the leading edge?

Every candidate score sums axis-aligned rectangles on a rotated grid using differences of integral-image samples. The bounding rectangle of all required coordinates identifies trailing rows and columns that can be dropped before computing the integral. Leading zeros cannot simply be assumed. Cutting away even apparently unused leading pixels can change the addition order and therefore the last bits of the fit.

The second variant also warps coordinate ramps and a unit coverage field once. At an image boundary the coverage gives the interpolation fraction beyond the final complete pixel. A precomputed remap is enabled only after an independent random probe agrees byte-for-byte with the original rotation. A failed probe retains the direct prefix path at that angle. Every fine rotation remains a direct operation.

## Reproduce

```sh
python -m pytest -q experiments/pose_runtime
python -m pose_runtime.study "$r"
python -m pose_runtime.study "$r" --verify
```

For the limited pilot, add `--pilot` on both study commands in a separate folder. The study stops at a mismatch. The deterministic report records each input identity, exposure, result, transfer and previous hold. The separate `timing.json` includes preparation, warm CPU and elapsed clocks. Use the paired mean difference for savings. Latency percentiles describe the distribution of individual calls. File access, simulation and camera readout are outside the timed region.

## Check the published files

The [checksums](SHA256SUMS) cover the full deterministic reports and example summaries. After running the documented commands, check the listed files from the repository root.

```sh
manifest="$PWD/experiments/pose_runtime/SHA256SUMS"
(cd "$r" && shasum -a 256 -c "$manifest")
```

Use `--verify` on the respective reader, fit or replay command for an exact comparison of its own outputs. Timing measures the current host and produces no stable digest.
