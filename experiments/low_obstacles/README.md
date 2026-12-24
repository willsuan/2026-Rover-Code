# Checking low obstacles at the fingers

[Results](RESULTS.md) · [Experiment design](PROTOCOL.md) · [Previous transfer comparison](../grasp_revisit/README.md) · [Mechanical witness](../../ros2_ws/src/rover_replay/rover_replay/manip_exchange.py)

The original observer can pass a narrow path with a shallow block in it. Here the robot gets one more reason to abstain. It can accumulate spatial evidence from two cameras or use a small convolutional model of obstacle occupancy. Neither gets object poses, dimensions or simulated joint state. The controller, camera calibration assumptions, geometric interlocks, footprint and transfer witness are unchanged.

## Reproduce the study

Use the [numerical environment and thread limits](../visual_motion/README.md#reproduce) and the previously exported ONNX files from the [grasp study](../grip_depth/README.md). OpenCV loads these through its DNN module. Start at the repository root. Set `out` to the directory containing the frozen `head-net` and `surface-net` subdirectories. The commands below train both models from scratch and score the independent occupancy test.

```sh
export PYTHONPATH="$PWD/experiments:$PWD/ros2_ws/src/rover_replay:$PWD/ros2_ws/src/perception"
export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 VECLIB_MAXIMUM_THREADS=1 MKL_NUM_THREADS=1
r=run
d="$r/low-obstacles"
m="$r/low-pair"
t="$r/low-threshold.json"
python -m low_obstacles.archive "$d" fit0 fit1 fit2 fit3 dev cal test
python -m low_obstacles.train "$d" "$m" local distance
python -m low_obstacles.evaluate "$d" "$m" "$t"
python -m low_obstacles.evaluate "$d" "$m" "$t" --score "$r/low-results.json"
python -m pytest -q experiments/low_obstacles
```

After generating the [four parent decisions and mechanical archive](../grasp_revisit/README.md#reproduce-the-mechanical-comparison), run

```sh
a="$r/grasp-views"
b="$r/low-transfer"
python -m low_obstacles.transfer "$out/head-net" "$out/surface-net" "$m" "$t" "$a" "$b" solid0 solid1 solid2 stress wrong0 wrong1
python -m low_obstacles.results "$out/head-net" "$out/surface-net" "$m" "$t" "$a" "$b" "$r/low-transfer.json"
```

Every study command above takes `--verify` for full replay, including retraining. Keep all output paths distinct for a pilot with `--pilot` throughout. The pilot exercises the insufficient-calibration branch, so its withheld actions are a software check and provide no evidence of obstacle detection. Use the complete study to compare the vetoes. For a cross-device training experiment, `train --device cuda` requires a separate environment and output folder. Check predictions before comparing results. Numeric identity is specific to the training environment.

## Inspect one stationary capture

Use a [paired nine-frame recording](../grasp_revisit/README.md#compare-one-stored-observation). Set `capture` to the directory containing `capture.json` and `frames.npz`. The diagnostic consumes the trained numerical weights without PyTorch and emits a record only.

```sh
python -m low_obstacles.policy "$capture" "$out/head-net" "$out/surface-net" "$m" "$t" "$r/low-review.json"
```

Read `comparison.status` first. `parent_declined` means the original adaptive decision has already withheld the transfer. `registration_unavailable` or `missing_coverage` means the new check could not collect sufficient evidence. `veto` is evidence above the calibrated cutoff. `retained` only means the previous candidate was not removed. `comparison.retained` gives the names of previously validated **inspection** candidates for simulation. The optional substitute can come from the other search only in the same time window. The reader has no actuator interface.

## Auditable boundaries

| Question | Location | Check |
| --- | --- | --- |
| How is measured geometry registered? | [Geometry](geometry.py) | Stationary table plane, agreement between the two poses, and visible support |
| Where does ground truth enter? | [Labels](reference.py) and [archive](archive.py) | Synthetic object rectangles supply coverage labels and independent pad overlap |
| Can the model use acquisition order? | [Model](model.py) and [training](train.py) | Exchange-invariant fusion, mirrored augmentation and portable convolution comparison |
| How is the cutoff set? | [Evaluation](evaluate.py) and [reader](screen.py) | One maximum per empty fixture, separate development choice, disjoint tests |
| Can an inference create a new motion? | [Decision](policy.py) | Only names of separately inspected same-window proposals are returned |
| Which physical trial was reused? | [Replay](transfer.py) | Source manifest, calibrated capture, original decision record, placement turn and measured offset |
| What did the extra refusal cost? | [Scoring](results.py) | Attempt, completed delivery, contact, wrong object, slip and paired gains or losses |

The geometry and camera scale describe the existing virtual fixture. The measured distance feature assumes a particular handle shape. A change to the tool, viewing angles, depth calibration, approach axis or pad shape requires new data and validation. Missing evidence and occlusion are distinct from an empty surface. A low response does not establish clearance elsewhere on the arm or guarantee physical separation.
