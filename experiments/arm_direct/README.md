# Review a release from two stationary cameras

A small error in the estimated position of a tool can spoil a precise release. This reader estimates the error from the measured grip before pickup, then checks where the tool could land. If a direct approach to the desired offset fails the clearance checks, it also considers nearby positions on the measured boundaries.

[Design and comparisons](PROTOCOL.md) · [Results](RESULTS.md) · [Earlier neural policies](../arm_futures/) · [Independent calibration review](../table_witness/)

This is a file-based diagnostic. It cannot send a command or approve a transfer. All training and evaluation used simulation. The proposed release positions describe a fixed synthetic tool, gripper, station, camera pair and receiving area. The independent post-lift and release witness in the experiments has access to simulated measurements unavailable to the predictor.

## Try the reader

Use CPython 3.11 from the repository root. The camera reader uses NumPy and OpenCV. Shared measurement code imports MuJoCo. Reviewing an existing file neither runs physics nor requires PyTorch, ROS, a GPU or a copy of the training dataset. The issued model shares [the existing numeric weights](../arm_futures/weights/).

```sh
python -m pip install -r experiments/active_grasp/requirements.txt
export PYTHONPATH="$PWD/experiments:$PWD/ros2_ws/src/rover_replay:$PWD/ros2_ws/src/perception"
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 VECLIB_MAXIMUM_THREADS=1
r="$(mktemp -d)"
python -m grasp_revisit.recording fixture "$r/capture" --case empty --style clear --seed 1283102000
python -m arm_direct.reader "$r/capture" "$r/review.json" --marker-mm -3 5
python -m arm_direct.reader "$r/capture" "$r/review.json" --marker-mm -3 5 --verify
```

Here `empty` specifies the obstacle layout. The default request still contains the target tool. The marker is the requested displacement in world x and y from the nominal receiving point, measured in millimetres. It must lie within a 12 mm disk. A marker is an input coordinate. This reader never detects it from an image.

The [recording contract](../grasp_revisit/recording.py) requires a paired nine-exposure RGB-D record. Use full-resolution 160 × 160 RGB8 and co-registered float32 **axial depth** in metres at each exposure. Missing depth uses NaN. A slant range, unregistered depth, copied frame or upscaled thumbnail is unsuitable. Keep each eye's intrinsics, optical transforms, timestamps, uncertainty, clock epoch and identifiers in `capture.json`, with the exact arrays in `frames.npz`. A recorded source must use its own measured calibration and `source=recorded`. A valid file says nothing about the accuracy of that calibration. The separate [survey experiment](../table_witness/) illustrates one way to detect a change.

## Interpret the output

First inspect `grip.outcome` and `grip.proposed`. A rejected grip has no templates or release choices. A malformed capture fails the read. Keep the requested output path unique so an earlier valid result cannot be mistaken for an answer to another request.

The four entries in `choices` use the same admitted grip and release heading. All values suffixed `_mm` inside these entries are in the local release frame. For a column vector `q` in world millimetres, use `release_axes @ q` to express it locally. For a row vector of local offsets `u`, use `u @ release_axes / 1000` for the corresponding world offset in metres.

| Entry | Terminal correction | How it handles clearance |
| --- | --- | --- |
| `analytic` | None | Try four fractions along the straight line from a legal template |
| `state` | Camera-derived common offset | Same four fractions |
| `projected_geometry` | None | Keep the earlier result and check closer feasible offsets |
| `projected` | Camera-derived common offset | Same projection and final checks |

- `request_mm` gives the unconstrained estimate for the release offset. `chosen_mm` gives the selected offset after clearance checks. Both refer to the offset parameter, separate from the target and from the final tool location.
- `correction_mm` estimates the common residual between geometric and observed tool positions. `expected_mm` estimates the terminal tool position relative to the receiving point. `error_mm` is the distance **predicted** from that position to the marker. It may be zero even when the actual release misses.
- `fallback`, `fraction` and `checked` describe the original straight-line attempts. `route` identifies the selected source. `search` and `rechecked` describe any extra boundary search. An independent check runs on each proposed new offset before acceptance. A budget limit can leave the earlier result unchanged.
- `radius_mm` comes from the earlier [template calibration](../arm_futures/BIAS.md) on verified outcomes. The two optional accuracy tests compare the predicted distance alone or that distance plus the radius with 5 mm. They do not bound contact or loss. The calibration does not guarantee coverage for new offsets, different equipment, unfamiliar materials or a moving scene.

## Recreate the paired study

This comparison additionally requires the earlier learned policies and PyTorch. All predictors are already fitted. Use the same environment variables as above.

```sh
python -m pip install -r experiments/arm_futures/requirements.txt
python -m pytest -q experiments/arm_direct
python -m arm_direct.study "$r" matched appearance negative
python -m arm_direct.score "$r" "$r/report.json"
python -m arm_direct.demo "$r/demo" --archive "$r"
python -m arm_direct.bench "$r" "$r/timing.json"
python -m arm_direct.demo "$r/loss" --part appearance --index 80
```

Use a fresh directory and append `--pilot` to the study, score, archive demo and bench commands for the reduced run. Skip the final loss example on the pilot, which has no start 80. Use `--verify` on individual commands to recompute and compare exact results, except for timings. Different numerical stacks may change traces or near-tie decisions. After the full run, compare the deterministic report and example manifest with [the published digests](SHA256SUMS).

```sh
manifest="$PWD/experiments/arm_direct/SHA256SUMS"
(cd "$r" && shasum -a 256 -c "$manifest")
```

In `report.json`, each group has one marker per start. Read `methods` and `precision.hits` against **all** starts, including holds. A pre-grip accuracy veto counts as another hold. `unique` counts simulated transfers once per distinct command within a start. The experiments reuse identical commands. `forecasts` includes conditional accuracy only where release was independently verified. `paired_pp` gives whole-start comparisons in percentage points, plus the mean error change in millimetres over jointly verified starts.

## Inspect a replay

For one fresh output use `python -m arm_direct.demo "$r/one" --part matched --index 0`. A requested index always retains its outcome. In the archive-based export, examples are selected after scoring to illustrate differences.

Read `demo/index.json` for filenames. Follow `file` for the [continuous release episode](../arm_futures/README.md#aim-between-templates), then `overlay` for the projection data and the exact episode digest. The `indices` map each camera-only decision to a physical rollout when departure was reached. A withheld accuracy policy has no executed branch of its own. A failure before departure may have a shared failed trial and no release index.

For a local command-space view, plot `condition.disks_mm` as two circles using center x, y and radius. An allowed command must fit inside both. Shade the union of `forbidden_xyxy_mm` from lower to upper corners. These are offsets excluded by measured points, separate from the physical obstacle locations. `ordered_mm` contains geometric candidates in distance order. The actual choices and estimated tool locations are under `measurements`. An empty list or an absent condition is possible.

The first suitable successful example includes a **separate forced slip**. Append `intervention.trace` to the episode's common `prefix`. Use the unmodified camera prediction and release branch up to departure. The intervention lowers simulated friction only after the observed prefix. The independent monitor stops the altered branch. There is no later observed endpoint or score. The injected failure is excluded from the benchmark.

An admitted release in this experiment still needs an independent way to measure grip, loss, actual drop location and any unintended contact. A gripper position alone cannot prove that a tool arrived. An endpoint clearance check cannot validate a swept path or recover hidden obstacles.
