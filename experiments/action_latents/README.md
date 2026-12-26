# Seven futures for one rover

Predict what changes if the *same* rover requests a different turn. The inputs stop at decision time. The training targets come from seven independent restores of the same simulated state. Each branch is integrated for two seconds. No robot, network, vehicle bus, external API or motor controller is needed for the small example.

See the [held results](RESULTS.md), [precision and image sizes](VIDEO.md), [camera consistency failures](association/RESULTS.md) and [separate suspension experiment](envelope/RESULTS.md).

Read the [design](PROTOCOL.md), [optimization choices](TRAINING.md) and [development decision](SELECTION.md). For a larger run use the [batch guide](cluster/README.md). The frozen video features are optional outside the full comparison. The [camera generator](imagine/RESULTS.md) asks whether imagined views distinguish the commands. The [CPU trials](efficient/RESULTS.md) check the full cost of making a guarded choice.

Follow the individual tests of [generated training targets](augmentation/RESULTS.md), [first impact](impact/RESULTS.md), [missing wheel measurements](missing_rates/RESULTS.md), [short-term response memory](identification/RESULTS.md) and [agreement between depth and color](alignment/SELECTION.md). The last reader has reached calibration only.

For a 3D comparison, build the [offline seven-drive review](../../tools/drive_review/film/choices/README.md). It includes five original simulation starts, all 35 articulated outcomes and images from the trained camera generator.

## See the seven alternatives immediately

Install Python 3.11, NumPy and OpenCV, then run in a new shell from the repository root. No training dependencies are used by this example.

```bash
source experiments/action_latents/cluster/runtime.sh
python -m action_latents.example 15
python -m action_latents.example 0 --json
```

These two development inputs are small synthetic observation arrays without future labels. The [portable reader](portable.py) verifies the command schedule, uses the numerical references below and runs one 45,365-parameter student. Output slots 0 to 6 run from right turn to left turn in the forward-left body convention. Support means sufficient measurements, never clearance.

The two examples deliberately illustrate different errors. In start 15, plan 3 scored 92.6% strike probability and struck at 1,546 ms. Plan 2 scored 63.2% despite getting through. In start 0, plan 5 scored only 0.072% and struck at 1,900 ms. These are pre-calibration probabilities. Neither table authorizes a decision.

The [parity check](parity.py) compared the NumPy port to CPU PyTorch on all 1,024 development starts. Inputs were matched by digest. Six configurations (including the ensemble) saw five camera and gyro conditions, and a seventh saw absent wheel measurements. Maximum absolute state-component difference was below 4 × 10⁻⁷, maximum probability difference below 1.6 × 10⁻⁶. All 476,160 comparisons of support-only selections agreed across five goals and three methods. Those repeated choices share the same starts. This tests arithmetic and abstention, without applying calibrated probability thresholds or establishing physical transfer.

## Run a small fit locally

Use Python 3.11, the [offline environment](../../tools/offline/README.md) and a new output directory outside the source tree. The example below uses the reference Python path. It runs from the repository root in Bash. Sixty-four starts are for exercising the program, not estimating accuracy.

```bash
set -eu
source experiments/action_latents/cluster/runtime.sh
run="$(mktemp -d)"
reference="$PWD/experiments/action_latents/reference"
python -m action_latents.corpus "$run/source" fit dev --limit 64 --serial-reference
for part in fit dev;do
    python -m action_latents.cache "$run/source" "$reference" "$run/observations" "$part" --numpy
done
python -m action_latents.fit "$run" "$run/models" sadl supervised --epochs 2 --batch 16
python -m action_latents.fit "$run" "$run/models" sadl supervised --epochs 2 --batch 16 --verify
python -m pytest -q experiments/action_latents
```

This leaves fit histories, weights, observations, simulation sources and their digests in `$run`. A successful second pass matches the saved model bytes and curves. Use the same platform and libraries for exact comparisons. Roundoff near a contact boundary can change one trajectory on a different solver build.

## Follow an observation

1. [Capture](capture.py) stores four historical views, the stereo disparity, 20 pairs of past demands, six wheel rates, a yaw rate and the candidate sequences. It records targets in a separate namespace. Raw future views are never needed for inference.
2. [The reader](observe.py) derives strip heights and support from the current depth image on predicted paths. It loads numerical, simulation-trained references from [adaptive dynamics](../rover_dynamics/README.md), [terrain response](../terrain_forecast/README.md) and [contact ranking](../contact_study/README.md). Their identities are checked at load time. No-wheel mode samples ideal kinematic paths and removes all wheel-dependent priors.
3. [The predictor](network.py) encodes a start once, updates a recurrent state per action at four boundaries and decodes position, heading, rolling error, tilt and two-second contact risk. The direct actor uses the common context, steering templates and a requested pose. The latent selector instead compares the predicted trajectory key with that pose. Supervision of these choices uses outcomes only while fitting.
4. [The evaluation](evaluation.py) binds two completed development sets by digest. On fresh calibration states, it fixes the radius needed to cover *all* four points of *all* seven trajectories, along with separate strip and risk thresholds. [Screening](screening.py) joins admission sets, scores every held start, preserves refusals and bootstraps by start.
5. The illustrative forecasts apply only to this camera, solver and menu. A missing frame, a false match, high slip and unknown mechanical tolerances have different consequences. A compact network cannot authenticate an exposure or verify its own trajectory. This code offers no driving interface.
