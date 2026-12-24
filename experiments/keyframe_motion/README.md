# Recurrent stereo keyframes at half the camera rate

[Decision and results](RESULTS.md) · [Original criteria](PROTOCOL.md) · [Learning design](FIT.md) · [Selected epoch](SELECTION.md) · [Uncertainty](DIAGNOSTIC.md) · [Measure cost](TIMING.md) · [Review a completed recording](../../tools/rover_lab/keyframe_review.md)

The filter tracks the difference between its best location and an estimate from requests and body rotation. An overlap between two images constrains the **change** in this difference. A short exposure pair provides recent motion. An additional pair one second apart can correct accumulated error. [The model](model.py) weights those constraints against continuing the prior and can apply a bounded residual. A short history preserves the anchor poses. Past estimates never change.

To use the [exported parameters](profile.py) with the measurement conventions in [the stereo protocol](../visual_motion/PROTOCOL.md), pass a launch pair or `None`, followed by a sequence of complete 100 ms blocks. The first index is one. The calibrated placeholder camera has two rectified grayscale images, each 192 × 120. Body rotation samples include both ends of each block. There is no speed sensor input.

```python
from keyframe_motion import edges, online, profile

model = profile.load().reader
front = edges.Frontend(up, first, mode=model.recipe.mode)
reader = online.Filter(model, first is not None)
for index, requests, gyro, pair in blocks:
    obs = front.update(index, requests, gyro, pair if index % 2 == 0 else None)
    result = reader.advance(obs)
    print(result.pose, result.reason)
```

A position change after a gap is applied only when the new exposure becomes available. It is unsuitable as a velocity measurement. See [the review guide](../../tools/rover_lab/keyframe_review.md) for usable input files. The deployed reader in this experiment needs no learning framework, native extension, simulator, ROS installation or reference trajectory.

## Rebuild from scratch

From the repository root use the [offline environment](../../OFFLINE.md) and the [ground extension build](../../tools/ground_alignment/README.md). Use a clean work directory, the same CPU numerical libraries and Python 3.11. The selection pools from [the targeted training experiment](../slip_recovery/README.md) may be reused. Only their physics and selection manifests are needed. The native sampler is used by the 10 Hz comparison.

```bash
set -e
export PYTHONPATH="$PWD/build/ground:$PWD/experiments:$PWD/ros2_ws/src/rover_replay:$PWD/ros2_ws/src/perception"
export VECLIB_MAXIMUM_THREADS=1 OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 MKL_NUM_THREADS=1
s=run/slip-search
k=run/keyframe
p=$k-pool
x=$k-data
m=$k-models
seed=490611
for part in train0 train1 train2 train3 dev cal
do
  python -m rover_dynamics.episodes "$s/$part" compound 4096 --seed "$seed"
  python -m slip_recovery.screen "$s" "$part"
  seed=$((seed+1))
done
python -m keyframe_motion.capture "$s" "$p" "$x" train0 train1 train2 train3 dev cal
python -m keyframe_motion.train "$s" "$p" "$x" "$m" short sparse dense instant short_bias sparse_bias dense_bias
python -m keyframe_motion.select "$s" "$p" "$x" "$m"
python -m keyframe_motion.calibrate "$s" "$p" "$x" "$m"
python -m keyframe_motion.profile "$s" "$p" "$x" "$m" experiments/keyframe_motion/keyframe-reading-1.json --verify
python -m rover_dynamics.episodes "$p/0" compound 4096 --seed 631133
python -m rover_dynamics.episodes "$p/1" compound 4096 --seed 631151
python -m keyframe_motion.capture "$s" "$p" "$x" test{0,1}-{normal,bands,dust,soft,gap,blind,raised} ordinary
python -m keyframe_motion.evaluate "$s" "$p" "$x" "$m" "$k-results"
python -m keyframe_motion.timing "$s" "$p" "$x" "$m" "$k-timed.json" "$k-time-1.json"
python -m keyframe_motion.timing "$s" "$p" "$x" "$m" "$k-timed.json" "$k-time-2.json" --verify
python -m pytest -q experiments/keyframe_motion tools/rover_lab/test_keyframe_review.py
```

Add `--verify` to each generating command to repeat the corresponding step and compare the stored bytes. Timing verification takes a fresh path for the wall times. A fresh model on another numerical stack is a new experiment. The distributed profile checks its source and numeric identities when loaded. Preserve it when testing a new fit.

The [capture](capture.py) keeps compact evidence, source identities and hashes of the pixels instead of storing the raw frames. The [comparison](comparison.py) checks identity across optical variations and pairs the resampling by physical motion. `report.json` records the scores and uncertainty, `index.json` records motion and pixel identities and `predictions.npz` contains every prediction, support mask and radius for independent review. The [timing program](timing.py) remakes the exposures and checks agreement with these predictions before reporting cost.
