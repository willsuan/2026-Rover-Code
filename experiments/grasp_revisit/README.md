# Stationary grasp comparison

[Results](RESULTS.md) · [Experiment design](PROTOCOL.md) · [Original observer](../grip_depth/README.md) · [Camera and clock contract](../grip_depth/pair_review.py)

A narrow gap can make the first supported grip less stable. Extra observations may improve the estimate. This experiment compares two changes on the same images, with both pre-existing neural observers frozen. It remains separate from the existing five-frame path and has no actuator output.

**Known counterexample.** Pilot scene 49560006 contains a low block 8.86 mm tall. The original choice clears it. The finer search moves the grip from a 16.3 mm rear offset to an 11.8 mm rear offset. The left virtual pad hits the block at 1,154 ms. The combined variant also fails. The existing geometric check looks for at least four side readings above 10 mm. Just three exceed this height near the newly preferred point. An observation labeled `observed` is a hypothesis for simulation. It can still hit an obstacle.

## Compare one stored observation

Use the [grasp dependencies and earlier trained models](../grip_depth/README.md). From the repository root, with `out` pointing to those model bundles, run

```sh
export PYTHONPATH="$PWD/experiments:$PWD/ros2_ws/src/rover_replay:$PWD/ros2_ws/src/perception"
d=run/grasp-extra
python -m grasp_revisit.recording fixture "$d" --case empty --style holes --seed 41353000
python -m grasp_revisit.recording inspect "$d" "$out/head-net" "$out/surface-net" "$d/review.json"
```

Append `--verify` to either command to reproduce the corresponding files. Try `--case pinch --style holes --seed 41403014` in a different directory to inspect a two-sided obstruction. A previously rejected point looks promising with additional images, but registration moves too much across the two windows.

For recorded inputs follow the [earlier two-camera format](../grip_depth/README.md#inspect-saved-exposures), changing `schema` to `paired-rectified-nine-v1`. Store nine frames per calibrated view with contiguous sample numbers and unique payloads. Use both `first_ms` for the five-frame observation time and `now_ms` for all nine. The sixth exposure must start strictly after the first observation time, including its stated time uncertainty. The first five samples are identical to the inputs of the original reader. The inspector validates the entire supplied capture before reporting anything. It computes the four-way comparison offline. It does not establish that either time is achievable on a particular processor or verify that a table is physically still.

## Reproduce the mechanical comparison

Use the same numerical stack as the [wheel and camera studies](../visual_motion/README.md) with the frozen head and contact ONNX bundles. MuJoCo is required for the contact experiment. Run

```sh
a=run/grasp-views
python -m grasp_revisit.archive "$out/head-net" "$out/surface-net" "$a" solid0 solid1 solid2 stress wrong0 wrong1
python -m grasp_revisit.score "$out/head-net" "$out/surface-net" "$a" run/grasp-views.json
python -m pytest -q experiments/grasp_revisit experiments/grip_depth
```

Use `--pilot` in a separate output directory for 12 scenes per group. Use `--verify` on both commands for a full reconstruction. The scorer checks all source, input and output identities, scene ordering, the decision ledger and independent evidence requirements. [The mechanical evaluator](trial.py) queries true geometry only after the plan is fixed. It runs an identical deterministic action once when several policies select it. The numbers include initial holds. A wrong object selected by the vision system counts even if the proposal is later vetoed.
