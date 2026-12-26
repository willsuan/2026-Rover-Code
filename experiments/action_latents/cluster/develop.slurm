#!/bin/bash
#SBATCH --job-name=rover-dev
#SBATCH --partition=acpu
#SBATCH --qos=cpu-normal
#SBATCH --time=00:12:00
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=1
#SBATCH --mem=6G
set -euo pipefail
umask 077
: "${ROVER_ENV:?point at a Python virtual environment}"
: "${ROVER_DATA:?point at a private run directory}"
source "$ROVER_ENV/bin/activate"
source experiments/action_latents/cluster/runtime.sh
sha256sum --check --quiet SHA256SUMS
source experiments/action_latents/cluster/local.sh
source experiments/action_latents/cluster/study.sh
run_rover_development "${1:?fit category}" "${2:?primary or video}"
