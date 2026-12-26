# One grasp, several possible releases

The tool is already in the gripper. A target marker is near the receiving point. Should the arm use its usual release offset, move along the observed handle, or move across it?

This offline experiment compares direct goal conditioning, retrieval in a learned representation, physical corrections and measured geometry. The simulated arm lifts a free tool under a fixed regulator. Alternative releases from the same lift are replayed separately. An independent monitor checks each transfer. The first comparison ranks up to six approved templates. A separate test lets the methods propose a new offset for an independent clearance check.

The predictive model uses an action-conditioned joint embedding predictive architecture (JEPA). Its target encoder learns from simulated terminal coordinates and follows a moving average of the online encoder. The visual inputs are small measured crops from both cameras. The direct inverse instead learns a mapping from an observed lift and requested position to a release shift. These are local implementations of the two design ideas. They use no pretrained video encoder or outside action weights. The arm's distance constraint is a separate experimental loss. Results here cannot establish the performance of V-JEPA, INTACT or SADL.

[Protocol and limitations](PROTOCOL.md) · [Common correction](BIAS.md) · [Continuous requests](CONTINUOUS.md) · [Results](RESULTS.md) · [Stationary grip and release](../active_grasp/)

## Recreate one example

Run from the repository root. The supplied weights use synthetic observations only. These commands require neither ROS nor a GPU. An existing environment with matching package versions also works.

```sh
python3.11 -m venv .venv-arm
. .venv-arm/bin/activate
python -m pip install -r experiments/arm_futures/requirements.txt
export PYTHONPATH="$PWD/experiments:$PWD/ros2_ws/src/rover_replay:$PWD/ros2_ws/src/perception"
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 VECLIB_MAXIMUM_THREADS=1
r="$(mktemp -d)"
python -m pytest -q experiments/arm_futures
python -m arm_futures.example "$r/example" --part matched --index 0 --goal 3
python -m arm_futures.example "$r/example" --part matched --index 0 --goal 3 --verify
```

The example command needs only the checked-in models and the specified simulation seed index. Goal zero is the center. Goals 1–6 lie 6 mm away, and 7–12 lie 12 mm away. Every run includes the usual independent grip and release checks. If the tool cannot be picked up, the output records the refusal or physical failure. It never substitutes a different scene. Use different output folders for different requests.

## Run the comparison

The fit, development and held-out archives have separate scene seeds. The trial program writes small blocks and checks their content and configuration when loading or resuming a run. The following sequence also trains new release models. To score with the supplied policies, create the three held-out archives only and replace `"$r/models"` with `experiments/arm_futures/weights` in the remaining commands.

```sh
c="$PWD/experiments/active_grasp/confirmation.json"
o="$PWD/experiments/active_grasp/offsets.json"
python -m arm_futures.trial "$c" "$o" "$r" fit dev
python -m arm_futures.learn "$c" "$o" "$r" "$r/models"
python -m arm_futures.trial "$c" "$o" "$r" matched appearance negative
python -m arm_futures.score "$c" "$o" "$r" "$r/models" "$r/report.json"
python -m arm_futures.decompose "$c" "$o" "$r" "$r/models" "$r/decomposition.json"
python -m arm_futures.replay "$c" "$o" "$r" "$r/models" "$r/demo"
python -m arm_futures.bench "$c" "$o" "$r" "$r/models" "$r/timing.json"
```

For a shorter pipeline run, append `--pilot` to every command and use a fresh directory. The pilot uses its own trials and predictors with the original pre-pick readers. Add `--verify` to a previous command to recompute its output and compare bytes. Timing creates a new measurement and cannot be reproduced byte for byte. Different processors or numerical libraries may also lead to differences in fitted weights or near-tie decisions. The numeric weights have a content digest and are loaded with object deserialization disabled.

## Fit a common correction

An [additional comparison](BIAS.md) asks whether the geometry needs the same offset for every release at a lift. It reuses the same fit and evaluation trials. The first command fits the three corrections in the same folder as the other policies. Skip that command and use the supplied weights folder to score without retraining.

```sh
python -m arm_futures.bias "$c" "$o" "$r" "$r/models"
python -m arm_futures.bias_report "$c" "$o" "$r" "$r/models" "$r/bias-report.json"
python -m arm_futures.bias_report "$c" "$o" "$r" "$r/models" "$r/bias-timing.json" --timing
python -m arm_futures.bias_replay "$c" "$o" "$r" "$r/models" "$r/bias-demo"
```

The replay selects the largest observed error reduction and increase crossing the 5 mm threshold on distinct starts. It also looks for a failed option after departure, an earlier grip loss or contact, and a withheld grip. The examples illustrate outcomes. They cannot estimate success rates. Add `--corrected` to the single-example command to include these three additional predictors. Their offsets are expressed in local and world millimetres. The variable and constant radius fields refer to calibration on verified transfers only.

```sh
python -m arm_futures.example "$r/gain" --part matched --index 229 --goal 2 --corrected
python -m arm_futures.example "$r/regression" --part matched --index 208 --goal 5 --corrected
python -m arm_futures.example "$r/hold" --part matched --index 1 --goal 0 --corrected
```

## Check post-departure failures

This [separate intervention](INTERRUPTIONS.md) changes sliding friction or the opening actuator after choosing the release. Use the original matched and appearance archives and policy weights. Run the simulator in its own process.

```sh
python -m arm_futures.interruptions "$c" "$o" "$r" "$r/models" "$r/faults"
```

In `faults/example.json`, concatenate the shared `prefix` and one of `conditions.{nominal,slip,stuck}.trace`. Each branch has an independent `witness` and `reason`. The interventions start just after the controller sample at `trigger_ms`. Keep the same predictor path for all three. A rejected transfer has no observed terminal placement score. Stop the replay at the last available sample. The simulation does not show what happens to the payload after a stop.

## Aim between templates

The [continuous study](CONTINUOUS.md) compares a true inverse network with latent search, measured geometry and the common correction on different starts. Each trial has one fresh, continuously sampled marker. The inverse learns from the achieved endpoints of the original fit commands. At evaluation, every distinct new release must pass the same placement screen and go through physics. The selection receives only measured pre-departure information and the requested marker.

```sh
d="$r/continuous"
p="$r/models"
python -m arm_futures.inverse "$c" "$o" "$r" "$p"
python -m arm_futures.command_trial "$c" "$o" "$d" "$p" matched appearance negative
python -m arm_futures.command_score "$c" "$o" "$d" "$p" "$d/report.json"
python -m arm_futures.command_resolution "$c" "$o" "$d" "$p" "$d/precision.json"
python -m arm_futures.command_bench "$c" "$o" "$d" "$p" "$d/timing.json"
python -m arm_futures.command_demo "$d/demo" --archive "$d" --policies "$p"
```

To run directly with the issued predictors, set `p="$PWD/experiments/arm_futures/weights"` and skip the inverse fit. To recreate just one example, the following command needs only the checked-in models.

```sh
python -m arm_futures.command_demo "$r/marker" --part appearance --index 50
python -m arm_futures.command_demo "$r/marker-hold" --part matched --index 0
```

The continuous example JSON has a `choices` dictionary. Each index identifies the executed branch in `rollouts`. The original and proposed landing offsets are in world metres. A proposed `request_mm` is in the local wrist frame before the final geometric screen. A zero `fraction` indicates fallback to the existing nearest template. If a grip was withheld or failed before departure, there are no release choices. A measured early failure still appears in `rollouts`.

The `searches` dictionary contains each method's two ordered sets of candidate offsets and scores. The first stage has 169 evaluations and the second has 49. Projection onto the adjustment disk can produce duplicate points. For a row-vector offset `u`, compute `u @ release_axes / 1000` for the world displacement in metres. This is a candidate command displacement, distinct from the predicted tool location. The index `winner` refers to that stage's highest score before the final placement screen. The replay rechecks the winning point and score for every search.

Every recorded branch includes three forecasts of the load's path when the lift succeeded. The additional `predictors` dictionary shows what each diagnostic model would predict for that executed command. Those outputs are computed on the union of all selected commands for replay only. They do not serve as the original ranking list. In particular, `inverse` produces a command directly. The `direct` method searches with a learned utility function.

## Extract the small numeric policy

The distilled scorer for the six-template comparison uses 486 numbers. [The small reader](portable.py) needs only Python and NumPy. It ranks preprocessed candidate arrays in the original order and returns no choice if there are no options. Its inputs are the measured state, actuator history, available local commands with their geometric estimates, and a local goal. The independent observations and clearance checks must already have been made. This offline reader cannot assess a new scene or create a legal release.

```sh
python -m arm_futures.portable "$r/distilled.f32"
python -m arm_futures.portable "$r/distilled.f32" --verify
python -m arm_futures.portable_check "$c" "$o" "$r" "$r/distilled.f32" "$r/portable.json" --timing "$r/portable-timing.json"
```

The last command uses PyTorch and the held archives to compare all selected indices and model outputs with the original fit. Use the full issued weights and drop the timing argument for exact verification. The binary payload uses little-endian 32-bit floats and is derived from the existing policy file.

## Read the score

- **Task outcome** is under `groups.matched` or `groups.appearance`. Use `requests` as the denominator for `methods.*.within_5` or `within_10`. Every hold or failed transfer scores zero. Marker-specific variation is in `by_marker`. Only verified transfers contribute to the conditional error quantiles.
- **Physical trial counts** are under `attempts`, including the first failed lift if it stopped before departure. `commands` counts all options generated at successful departures. The same physical option can be selected for multiple markers. The per-policy event counts therefore refer to requests and can exceed the number of physical trials.
- **Paired differences** are in percentage points under `paired_pp`. `positive` and `negative` count starts whose aggregate score changed, while `gains` and `regressions` count individual requests. `vs_geometry` lists changed incidents and the affected marker indices. `upper_bound` uses evaluation-only outcomes to describe the options. It is unavailable to every selector.
- **Predictions** include per-option event calibration for the learned selectors, measured carry-drift errors and endpoint errors where available. `change` measures the predicted displacement between two verified commands from the same start. The reported pairs overlap. The three-dimensional `trajectory` comparison is a separate diagnostic trained after the policies were frozen.
- **Stress tests** use zeroed actuator history and cycling of valid options against their recorded outcomes. Those interventions do not change the independent clearance check. `negative` counts non-target proposals. No non-target goes through the simulated arm.

## Audit the example files

Open `index.json` and follow its episode filenames. The camera PNGs and physical body boxes use the [stationary replay format](../active_grasp/README.md#reading-a-replay). These are synthetic camera measurements before motion and instrumented MuJoCo poses during motion. No generated image is substituted for a sensor frame.

Each episode includes a world-space `marker_m`, a 5 mm request radius and the shared `prefix` through departure. From close onward the samples include simulated left and right actuator efforts in `jaw_effort_n` and controller adjustment in `trim_m`. The usual `load_n` field measures upward support through contact. Support force and the true load position are withheld from the models.

For option `i`, append `rollouts[i].trace` to the common prefix and honor the recorded millisecond timestamps. A separate `impact` may occur between controller samples. If the first transfer stops before departure, there is one failed attempt, no shared lift and no ranked release.

`rankings[method].selected` indexes the chosen option. Each `values[i]` entry holds the relative utility and any available verification, contact, loss and drift forecasts. The scalar utility has no probability interpretation. The direct scorer has no predicted endpoint. The latent endpoint is a detached coordinate probe. Its disagreement reports ensemble spread in millimetres. Both are diagnostics independent of latent distance ranking.

`rollouts[i].forecast_m` contains three optional 19 × 3 paths in world metres. The labels in `forecast_steps` identify normalized phases. On a verified rollout, `trajectory.path_m` and `trajectory.ms` give the actual interpolated positions and times. Align the pictures by phase. Predictors have no observed duration at ranking time. Keep the complete physical trace for motion playback. The short forecasts cannot show an unanticipated obstacle strike.

This is a synthetic, single-choice benchmark. The motion controller and visual safety checks are fixed. The learned predictors provide no command, drive interface, motor approval or evidence of successful transfer to real hardware.

## Check the published experiment

The [checksums](SHA256SUMS) cover the issued deterministic full-study reports and illustration manifests. From the repository root, after the full run above, check those files with

```sh
manifest="$PWD/experiments/arm_futures/SHA256SUMS"
(cd "$r" && shasum -a 256 -c "$manifest")
```

This check covers the listed files. Add `--verify` to the individual trial and replay commands to compare physical traces, predictions and images as well. The held-out results were produced on CPython 3.11 with the pinned numeric packages. Different builds may change the last digits of fits or simulation traces.
