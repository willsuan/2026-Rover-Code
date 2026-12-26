# Causal stereo fusion

[Comparison criteria](PROTOCOL.md) · [Data splits](DATA.md) · [Fit and controls](FIT.md) · [Timing, uncertainty and glare](UNCERTAINTY.md) · [Rebuild the comparison](REPLAY.md)

This offline experiment compares 16 fixed rules and six learned filters on the same simulated drives. Each combines camera displacement constraints with a command and gyro estimate. A single recent match can support at most one extra interval of extrapolation. During a longer outage the underlying estimate keeps evolving. The inferred offset holds until fresh evidence arrives.

## Checkpoint

The first check used a small end-to-end pilot. Two epochs used 72 training, 30 development and 30 calibration examples. The selected pilot rule was `direct_1_0.75`. Across 90 small test drives, 50 time steps and all 22 candidates, the streaming and batch estimates agreed within 4.45 × 10⁻¹⁶. This checks implementation agreement. It provides no evidence for deploying the pilot winner. The [full comparison](RESULTS.md) selected a different reader. The latter met the pose and total runtime requirements for a controller experiment. The radius missed coverage on low progress, and moving glare exposed a large error.

## Resume or reproduce

Use Bash from the repository root with the [offline environment](../../OFFLINE.md) and [ground alignment](../../tools/ground_alignment/README.md). Set `r` to the experiment directory containing `slip-search` and `keyframe-data` from the [earlier experiment](../keyframe_motion/README.md). Use separate directories for pilot data. For a fresh run only, generate the three independent pools before continuing.

```bash
set -e
export VECLIB_MAXIMUM_THREADS=1 OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 MKL_NUM_THREADS=1
p="${r:?set the experiment directory}/precision-pool"
python -m rover_dynamics.episodes "$p/0" compound 4096 --seed 741251
python -m rover_dynamics.episodes "$p/1" compound 4096 --seed 741259
python -m rover_dynamics.episodes "$p/2" compound 4096 --seed 741263
```

For an existing run start here. Preserve completed chunks, including those in incomplete groups. Use `--verify` separately for regeneration checks.

```bash
set -e
export VECLIB_MAXIMUM_THREADS=1 OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 MKL_NUM_THREADS=1
s="${r:?set the experiment directory}/slip-search"
k="$r/keyframe-data"
p="$r/precision-pool"
c="$r/precision-controls"
x="$r/precision-data"
m="$r/precision-models"
tests=(test{0,1,2}-{normal,bands,dust,soft,gap,raised,lowered,pitch,blind} ordinary{0,1,2})
args=("$s" "$k" "$p" "$c" "$x")
python -m precision_motion.control "$p" "$c" "${tests[@]}"
python -m precision_motion.capture "${args[@]}" train{0,1,2,3} dev cal extra-train{0,1,2,3} extra-dev extra-cal
python -m precision_motion.train "${args[@]}" "$m" instant memory residual stacked hold coarse
python -m precision_motion.select "${args[@]}" "$m"
```

Repeat the development runs and record the selection digest as described in [the replay procedure](REPLAY.md). Only then capture the held presentations.

```bash
python -m precision_motion.capture "${args[@]}" "${tests[@]}"
```

Continue with the [independent replay, stress and timing checks](REPLAY.md#join-the-test-archive).
