#!/bin/bash
#SBATCH --job-name=rover-fit
#SBATCH --partition=acpu
#SBATCH --qos=cpu-normal
#SBATCH --time=01:15:00
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=4
#SBATCH --mem=20G
set -euo pipefail
umask 077
: "${ROVER_ENV:?point at a Python virtual environment}"
: "${ROVER_DATA:?point at a private run directory}"
source "$ROVER_ENV/bin/activate"
source experiments/action_latents/cluster/runtime.sh
sha256sum --check --quiet SHA256SUMS
source experiments/action_latents/cluster/local.sh
source experiments/action_latents/cluster/training.sh
case "${1:-}" in
    primary)
        stage_rover_training no_wheels
        source experiments/action_latents/cluster/parallel.sh
        run_rover_primary
        ;;
    video)
        export ROVER_PRECISION=fp32
        run_rover_fit cpu frozen hybrid
        ;;
    *) exit 1 ;;
esac
