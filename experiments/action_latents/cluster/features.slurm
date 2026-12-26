#!/bin/bash
#SBATCH --job-name=rover-video
#SBATCH --partition=aa100
#SBATCH --qos=gpu-normal
#SBATCH --gres=gpu:a100-40gb:1
#SBATCH --time=00:45:00
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=4
#SBATCH --mem=20G
set -euo pipefail
umask 077
: "${ROVER_ENV:?point at a Python virtual environment}"
: "${ROVER_DATA:?point at a private run directory}"
: "${ROVER_MODEL:?point at pinned V-JEPA 2 safetensors and configuration}"
source "$ROVER_ENV/bin/activate"
source experiments/action_latents/cluster/runtime.sh
sha256sum --check --quiet SHA256SUMS
python -u -m action_latents.frozen "$ROVER_DATA/source" "$ROVER_MODEL" "$ROVER_DATA/features" \
    --device cuda --batch 16 --precision "${ROVER_PRECISION:-fp32}" \
    --report "$ROVER_DATA/features/time-${SLURM_JOB_ID}.json" "$@"
