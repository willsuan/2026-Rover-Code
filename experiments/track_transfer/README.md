# Review a recorded vehicle's response to the next 20 demands

[Measured result](RESULTS.md) · [Delayed feedback](calibration/RESULTS.md) · [Fast CPU reader](native/README.md) · [Protocol](PROTOCOL.md) · [Training design](TRAINING.md) · [Decision](SELECTION.md) · [Independent scoring check](audit.py)

This is a two-second motion comparison on public Husky recordings. The predictor takes one second of past forward and angular requests, pose increments and inertial readings, plus a proposed control sequence. The input history is complete at the start of the sequence. It predicts local position and heading. It has no collision sensor, braking authority or device connection.

## Repeat the study

The source is the Northern Robotics Laboratory's [MTM-Pro data release](https://github.com/norlab-ulaval/MTM-Pro/tree/b709295634da3042bb555bcdfa307724943407b3/data), commit `b709295634da3042bb555bcdfa307724943407b3`. Credit the dataset authors and observe their [review and licensing notes](https://github.com/norlab-ulaval/MTM-Pro/blob/b709295634da3042bb555bcdfa307724943407b3/README.md#license). Use the original CSV files directly from that source. This study changes the split, observation set, model, time grid and scoring task. It makes no claim to reproduce the authors' scores. Neither original recordings nor fitted weights are included.

Use [Python 3.11 with the numerical packages](../../tools/offline/requirements.txt). The reference run used NumPy 1.26.4, PyTorch 2.8.0 and one Apple M4 CPU thread per fit. Use the exact [development](development.csv) and [reserved](reserved.csv) manifests. Each line gives a stem relative to the data directory, its file length and SHA-256. Append `.csv` to each stem. Keep files in their original directories without editing whitespace, line endings or clocks.

If the public data repository is checked out separately, point `MTM_ROOT` at its root. The commands below run in Bash from this checkout. They invoke only this repository's Python. A new scratch directory holds all generated models, scores and provenance. Do not execute code from the dataset checkout.

```bash
set -eu
: "${MTM_ROOT:?directory of the separate data checkout}"
export PYTHONPATH="$PWD/experiments:$PWD/ros2_ws/src/rover_replay"
export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 VECLIB_MAXIMUM_THREADS=1 MKL_NUM_THREADS=1
data="$MTM_ROOT/data/external_data/ugv/husky_dataset_src/pre_processed_post_rlrp-780/sets/online"
work="$(mktemp -d)"
home=experiments/track_transfer
key=e7457914e589edfb6b14a15fcaaccda6b07387cd1cc547abab43a27218b8beae
score=b0919bbe9ef0669429a1eb0c4ea004bf2461a6c6aceb12a9c63ac93cb428f796
python -m pytest -q "$home"
for check in "" --verify
do
    python -m track_transfer.train "$data" "$work/models" \
        direct physical teacher variance sadl inertial $check
done
for check in "" --verify
do
    python -m track_transfer.study select "$data" "$work/models" "$work/evaluation" $check
done
cmp "$work/evaluation/selection.json" "$home/selection.json"
for check in "" --verify
do
    python -m track_transfer.study score "$data" "$work/models" "$work/evaluation" \
        --selection "$home/selection.json" --expected "$key" $check
done
python -m track_transfer.audit "$data" "$work/evaluation" "$home/selection.json" \
    "$work/audit.json" --choice "$key" --score "$score"
python -m track_transfer.timing "$data" "$work/models" "$home/selection.json" \
    "$work/latency.json" --expected "$key"
```

A two-epoch development check can instead append `--epochs 2 --pilot --seeds 722801` to the training command, using a separate output. Pilots cannot unlock the reserved comparison. For an independent replication on a different platform, save your own selection and its digest before reading the reserved inputs. Keep that replication separate from the reference run. CPU library and architecture differences can change weights and selection. A different record cannot satisfy this run's exact audit.

## Check the input boundary

[recordings.admitted](recordings.py) accepts a batch of measured histories and proposed plans. For each history, provide 11 signed 64-bit timestamps in nanoseconds, 11 matched planar poses in metres and radians, 10 body angular readings in radians/s, 10 prior speed and steering commands and 1 to 20 proposed commands. Enter the requested speed first. Times correspond to interval boundaries. Provide each gyroscope reading from the interval's first instant. The study uses a horizontal launch frame. Confirm origin, axes, yaw convention and command interpretation against the installed system before preparing any different recording.

The caller must establish the active control mode and mark loss explicitly. A stale but plausible sensor can pass numerical checks. Even this study's apparent forward speed, measured heading and requested speed need not agree. Do not substitute an all-zero observation without flagging the outage. The released tables provide no guarantee of independent truth, live timing, pose availability or CU wheel calibration.
