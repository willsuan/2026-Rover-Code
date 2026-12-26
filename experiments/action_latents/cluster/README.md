# Replaying the experiment on a Slurm cluster

Use a private workspace, a supported compute allocation and a new destination per run. On CU Alpine, check [allocation scope](https://curc.readthedocs.io/en/latest/clusters/alpine/allocations.html), [CPU and GPU types](https://curc.readthedocs.io/en/latest/clusters/alpine/alpine-hardware.html) and [file placement](https://curc.readthedocs.io/en/latest/compute/filesystems.html) before submitting. Trailhead is a shared fair-share allocation for small benchmarks. A substantial lab training program needs a suitable project allocation. A queue forecast is neither a reservation nor a completed run.

## Inputs

From the repository root, create an archive outside the checkout. It contains the simulation sources, the two native sampling modules, a small set of numeric reference fits, and job definitions. It excludes private records, development outputs, credentials, images and third-party pretrained weights. The manifest covers the staged files individually.

```bash
python experiments/action_latents/cluster/stage.py /path/to/new/source.tgz
tar -tzf /path/to/new/source.tgz
```

Transfer this file by an approved method. Unpack in a new directory. Create an environment with Python 3.11 and [the pinned packages](requirements.txt) using a PyTorch build compatible with the compute node driver. Match the same NumPy and MuJoCo versions for simulation replay. The production CPU fit used the CUDA 12.8 distribution of PyTorch 2.8.0 on Linux, with computation explicitly set to CPU. Numerical identities can differ on other builds.

Stage [the pinned V-JEPA 2 weights](https://huggingface.co/facebook/vjepa2-vitl-fpc64-256/tree/b3c1679b7c34d3255ef3547f27c7b226aefab26f) separately if running the video comparison. Only `model.safetensors`, `config.json` and `video_preprocessor_config.json` are read. [The loader](../frozen.py) checks their SHA-256 values and operates offline. This approximately 1.3 GB checkpoint stays outside the source tree and the experiment outputs.

Export absolute directories for `ROVER_ENV` (the virtual environment), `ROVER_DATA` (new private persistent output directory) and `ROVER_MODEL` (three pinned files). Set `ROVER_ACCOUNT` to the assigned allocation in your shell. Work at the root of the unpacked bundle. The following commands use Bash. Run compilation through the scheduler. If Python headers are missing on compute nodes, supply matching headers from the same installation via `ROVER_PY_HEADERS`.

```bash
set -eu
umask 077
mkdir -p "$ROVER_DATA" logs
sha256sum --check --quiet SHA256SUMS
cluster=experiments/action_latents/cluster
source "$ROVER_ENV/bin/activate"
submit=(sbatch --account="$ROVER_ACCOUNT" --output=logs/%x-%j.log --error=logs/%x-%j.log)
"${submit[@]}" --partition=acpu --qos=cpu-normal --time=00:10:00 \
    --ntasks=1 --cpus-per-task=2 --mem=5G --job-name=rover-build "$cluster/compile.sh"
```

## Stages and dependencies

Each row below is an independent submission pattern. Wait for every upstream job to complete successfully before submitting its consumers. A job prepares a private work area under `SLURM_SCRATCH` and publishes one archive per completed partition. Leave existing archives intact when repeating a run. Reuse exact inputs from another run by copying those archives into fresh storage. The per-job timings and tar metadata can differ even when numerical payloads match.

| Stage | Arguments after `"${submit[@]}"` | Reads | Writes |
|---|---|---|---|
| Source | `"$cluster/corpus.slurm" fit dev` | compiled extension | `source/{fit,dev}.tar` |
| Reader | `"$cluster/observations.slurm" fit dev` | source and references | clean and no-wheel observations |
| Video | `"$cluster/features.slurm" fit dev` | source and frozen checkpoint | `video-fp32` |
| Reduced precision | `--export=ALL,ROVER_PRECISION=bf16 "$cluster/features.slurm" fit dev` | same | `video-bf16` |
| Primary fits | `"$cluster/cpu.slurm" primary` | source and observations | `fit-<id>` with 13 models |
| Video fits | `--export=ALL,ROVER_VERIFY=1 "$cluster/cpu.slurm" video` | source, observations and FP32 | `fit-<id>` with two models |
| Primary development | `"$cluster/develop.slurm" fit-<id> primary` | primary models and dev inputs | `dev-<id>/primary.json` |
| Video development | `"$cluster/develop.slurm" fit-<id> video` | video models and dev inputs | `dev-<id>/video.json` |

Repeat the three input-generation scripts, including both video precision settings, with `calibration test geometry lag_grip` in place of `fit dev`. These steps never select a model or evaluate outcomes. The test reader also generates the four corruptions. The optional [GPU training script](train.slurm) takes explicit variant names. It does not produce CPU-identical model signatures. Supply `sadl second third` in that order before `student` for complete distillation. Use `ROVER_EPOCHS=2` for a smoke run only.

## Evidence boundaries

First compare both development locks with the intended source version. To reproduce a new build with different byte identities, keep both new locks, review and preserve them in `experiments/action_latents/locks`, and stage a new source bundle before calibration. Use the same build of both native extensions. Never edit an existing manifest. Do not view test outcomes while changing design, seeds, criteria or precision.

After both decisions are frozen, set `core` and `video` to the two fit category names and `p` and `v` to the SHA-256 digests of `primary.json` and `video.json`.

```bash
"${submit[@]}" "$cluster/score.slurm" calibration "$core" "$video" "$p" "$v"
# After successful replay, set cal to eval-<calibration job id>.
# Set h to the printed digest of thresholds.json.
"${submit[@]}" "$cluster/score.slurm" test "$core" "$video" "$p" "$v" "$cal" "$h"
```

The calibration and assessment jobs rerun every prediction and choice before publishing. `summary.json` binds the forecasts and decisions inside each partition. `actions.npz` uses −1 for an explicit hold. `outcomes.npz` contains truth for scoring and must never be handed to a planner as a sensor input. `test` is the only primary test. A different geometry or friction variant reuses the same underlying draws. Keep them separate when reporting uncertainty.
