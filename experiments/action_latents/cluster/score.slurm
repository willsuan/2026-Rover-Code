#!/bin/bash
#SBATCH --job-name=rover-score
#SBATCH --partition=acpu
#SBATCH --qos=cpu-normal
#SBATCH --time=00:35:00
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=2
#SBATCH --mem=12G
set -euo pipefail
umask 077
: "${ROVER_ENV:?point at a Python virtual environment}"
: "${ROVER_DATA:?point at a private run directory}"
source "$ROVER_ENV/bin/activate"
source experiments/action_latents/cluster/runtime.sh
sha256sum --check --quiet SHA256SUMS
source experiments/action_latents/cluster/local.sh
source experiments/action_latents/cluster/score.sh
run_rover_score "$@"
