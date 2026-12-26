#!/bin/bash
#SBATCH --job-name=rover-corpus
#SBATCH --partition=acpu
#SBATCH --qos=cpu-normal
#SBATCH --time=01:30:00
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=8
#SBATCH --mem=12G
set -euo pipefail
umask 077
: "${ROVER_ENV:?point at a Python virtual environment}"
: "${ROVER_DATA:?point at a private run directory}"
source "$ROVER_ENV/bin/activate"
source experiments/action_latents/cluster/runtime.sh
sha256sum --check --quiet SHA256SUMS
source experiments/action_latents/cluster/local.sh
for part in "$@"; do
    python -u -m action_latents.corpus "$local_root/source" --workers "$SLURM_CPUS_PER_TASK" "$part"
    save_rover_part source "$part"
done
