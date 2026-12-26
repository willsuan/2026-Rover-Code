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
source experiments/action_latents/cluster/local.sh
for part in "$@"; do
    load_rover_part source "$part"
done
mode="${ROVER_PRECISION:-fp32}"
case "$mode" in fp32|bf16|fp16) ;; *) exit 1 ;; esac
python -u -m action_latents.frozen "$local_root/source" "$ROVER_MODEL" "$local_root/video-$mode" \
    --device cuda --batch 16 --precision "$mode" \
    --report "$local_root/time.json" "$@"
for part in "$@"; do
    save_rover_part "video-$mode" "$part"
done
cp "$local_root/time.json" "$ROVER_DATA/video-$mode/time-${SLURM_JOB_ID}.json"
