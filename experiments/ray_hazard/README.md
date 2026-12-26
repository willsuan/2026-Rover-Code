# Recovering small obstacles from paired depth

The [previous range estimator](../active_grasp/RESULTS.md#did-better-average-depth-hide-small-obstacles) reduced mean squared error across a whole table but flattened many 5–8.5 mm obstacles near the gripper. This experiment uses three possible heights to look for corroborating measurements in a second camera. It fits an error correction and a separate obstacle score using a synthetic renderer.

[Study design](PROTOCOL.md) · [Results](RESULTS.md) · [Original paired grasp study](../active_grasp/) · [Release alternatives](../arm_futures/)

All inputs and outcomes are synthetic. Every predictor works from supported camera rays. The training and scoring process uses clean renderer surfaces. The optional grasp study can withdraw a previously proposed grip and has no way to generate motion.

## Inspect a camera pair

From the repository root, use a separate CPython 3.11 environment or the existing replay environment with matching dependencies. Inference uses NumPy and OpenCV and needs no GPU. The supplied weights contain five small numeric predictors.

```sh
python3.11 -m venv .venv-rays
. .venv-rays/bin/activate
python -m pip install -r experiments/active_grasp/requirements.txt
export PYTHONPATH="$PWD/experiments:$PWD/ros2_ws/src/rover_replay:$PWD/ros2_ws/src/perception"
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 VECLIB_MAXIMUM_THREADS=1
g="$PWD/experiments/ray_hazard"
m="$PWD/experiments/active_grasp"
r="$(mktemp -d)"
python -m pytest -q experiments/ray_hazard
python -m ray_hazard.example "$g/weights.json" "$r/example"
python -m ray_hazard.example "$g/weights.json" "$r/example" --verify
python -m ray_hazard.example "$g/weights.json" "$r/interference" --condition pattern
```

Choose any index from 0 through 191 with `--index`. Each example includes original color images, the synthetic reference, four estimated height maps, camera transforms, true obstacle geometry and a grid of measurements near the block. All color maps use the same millimetre scale in `example.json`. Dark missing pixels have no estimate. Point coordinates are column, row. The 25 × 25 pixel rectangle uses the reference top to center a crop **after** making predictions. All estimates refer to the table plane before a grasp. The exported color is the ninth image and the estimators use the whole nine-exposure burst.

## Score the held tests

The height study runs independently. It fits per-ray operating points on its calibration partition, applies them to all conditions and stores per-scene data in `rows`. Shared support and paired uncertainty appear in `groups`. `groups.large` contains the union of the `low` and `thin` groups. Those rows are counted once.

```sh
python -m ray_hazard.score "$g/weights.json" "$r/report.json"
python -m ray_hazard.bench "$g/weights.json" "$r/timing.json"
```

The veto study uses the [coupled sensor archive](../active_grasp/FAULTS.md). If that archive already exists, skip its creation and substitute its path for `"$r/faults"`. The command below uses the same placed proposals, keeps every earlier refusal, verifies each reconstructed camera input against its digest and reuses each completed physical outcome. The veto has separate proposal-level thresholds calibrated on unobstructed scenes.

```sh
c="$m/confirmation.json"
o="$m/offsets.json"
python -m active_grasp.faults "$c" "$o" "$r/faults" small mixed negative
python -m active_grasp.faults "$c" "$o" "$r/faults" --score "$r/faults.json"
python -m ray_hazard.veto "$c" "$o" "$g/weights.json" "$g/gates.json" --score "$r/faults" "$r/veto.json"
```

The main comparison in `veto.json` is between `placed` and `paired`, separately in each group and camera condition. `eligible` counts nine-exposure proposals. `insufficient` counts those missing the required two-eye strip coverage. The denominator for task completion, contact and loss is `n` for each group, including all initial and additional holds, fixture refusals and unsuccessful transfers. These are simulated counts from a fixed family of tools, positions, cameras and materials. They cannot establish a physical clearance margin.

## Fit and audit

Training uses PyTorch on one CPU thread. The following checks regenerate both predictor weights and veto limits. For independent reruns replace the output paths with fresh files and omit `--verify`. Use that flag on all commands except timing to recompute and compare exact bytes. The source and input hashes are part of the model or score files. A different CPU or numerical stack may produce different weights.

```sh
python -m pip install torch==2.8.0
python -m ray_hazard.train "$g/weights.json" --verify
python -m ray_hazard.veto "$c" "$o" "$g/weights.json" "$g/gates.json" --verify
```

For a smaller pipeline check, fit a new pilot predictor and limits in a fresh directory. Append `--pilot` consistently to the training, calibration, scoring, timing, example and both sensor archive commands. Use the original `confirmation.json` and `offsets.json` in either size. A pilot model is only accepted by pilot commands.

## Check the published files

The [checksums](SHA256SUMS) cover the full deterministic reports and example summaries. After running the documented commands, check the listed files from the repository root.

```sh
manifest="$PWD/experiments/ray_hazard/SHA256SUMS"
(cd "$r" && shasum -a 256 -c "$manifest")
```

Use `--verify` on the respective reader, fit or replay command for an exact comparison of its own outputs. Timing measures the current host and produces no stable digest.
