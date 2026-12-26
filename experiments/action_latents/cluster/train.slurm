#!/bin/bash
#SBATCH --job-name=rover-fit
#SBATCH --partition=aa100
#SBATCH --qos=gpu-normal
#SBATCH --gres=gpu:a100-40gb:1
#SBATCH --time=01:00:00
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=3
#SBATCH --mem=16G
set -euo pipefail
umask 077
: "${ROVER_ENV:?point at a Python virtual environment}"
: "${ROVER_DATA:?point at a private run directory}"
source "$ROVER_ENV/bin/activate"
source experiments/action_latents/cluster/runtime.sh
source experiments/action_latents/cluster/local.sh
sha256sum --check --quiet SHA256SUMS
source experiments/action_latents/cluster/training.sh
run_rover_fit cuda "$@"
