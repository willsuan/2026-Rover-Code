#!/bin/bash
#SBATCH --job-name=rover-observe
#SBATCH --partition=acpu
#SBATCH --qos=cpu-normal
#SBATCH --time=00:30:00
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=3
#SBATCH --mem=8G
set -euo pipefail
umask 077
: "${ROVER_ENV:?point at a Python virtual environment}"
: "${ROVER_DATA:?point at a private run directory}"
source "$ROVER_ENV/bin/activate"
source experiments/action_latents/cluster/runtime.sh
sha256sum --check --quiet SHA256SUMS
source experiments/action_latents/cluster/local.sh
for part in "$@"; do
    load_rover_part source "$part"
    for fault in clean no_wheels;do
        python -u -m action_latents.cache "$local_root/source" reference \
            "$local_root/observations" "$part" --workers 2 --faults "$fault"
        save_rover_part observations "$part-$fault"
    done
    if [[ "$part" == test ]];then
        for fault in masked blank wrong_view gyro_bias;do
            python -u -m action_latents.cache "$local_root/source" reference \
                "$local_root/observations" "$part" --workers 2 --faults "$fault"
            save_rover_part observations "$part-$fault"
        done
    fi
done
