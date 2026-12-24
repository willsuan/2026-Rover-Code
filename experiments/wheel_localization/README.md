# Wheel and yaw replay

[Question and design](PROTOCOL.md) · [Results](RESULTS.md) · [Direction disagreement](POLARITY.md) · [Review a recording](../../tools/rover_lab/rates.md) · [Closed-loop experiment](../feedback_study/PROTOCOL.md) · [Portable reader](../../ros2_ws/src/rover_replay/rover_replay/local_motion.py) · [Receipt checks](../../ros2_ws/src/rover_replay/rover_replay/rate_stream.py)

How far did the chassis travel when a wheel was spinning? The estimator starts at a known local origin and uses only the previous requests and available measured rates. It predicts forward and lateral horizontal velocity in the middle heading of each completed 100 ms block. A separate horizontal gyro estimate supplies heading. Predictions evolve a continuous pose in the original frame. The model cannot recover a global heading, register a map or supply independent evidence of a target or a stop.

## What runs

* The delayed command baseline convolves the request history with the response of a two-tick queue and a 100 ms first-order process. The wheel baseline averages the available rim speeds. A second wheel baseline corrects for turn using the half-track before taking a median. Inputs and labels are defined in [signals.py](signals.py).
* A residual learner corrects the nominal forward speed and estimates sideways motion. All configurations expose the observed channels, requests, angular velocity, channel layout and derived disagreements. Twenty geometry and motion terms plus four left/right pairs and four configuration flags give 32 inputs.
* The point model uses a single hidden layer. The temporal observer adds four residual layers with skips of 1, 2, 4 and 8 blocks. Each layer uses one current and one past hidden state. Reflection pairs enforce a symmetric forward and antisymmetric lateral correction. A separate magnitude output tracks detached velocity residuals. The loss also penalizes the path and endpoint position errors. See [fit](train.py) and [batched NumPy implementation](model.py).
* The checked-in profile contains little-endian coefficients, provenance and the delayed response kernel. The portable implementation evaluates two reflected rows at a time, retaining 15 earlier hidden states and a finite command buffer. Its weights are read-only. A profile mismatch aborts loading. Inference needs NumPy and the replay package. Training needs PyTorch.

### Recording contract

`rate_stream.Stream` checks one local launch with a fixed sensor identity, mount calibration, layout and clock epoch. Channel order is FL, ML, RL, FR, MR, RR. Take the named subset in that order. Every measurement carries a horizontal yaw rate in rad/s. A request is the actual signed pair of speed demands issued over the preceding 20 ms in m/s. Controller duty, wheel torque and target wheel speed are different quantities.

Start with 100 independently known stationary samples. Reading 100 is a separate at-rest boundary reading. The first five moving intervals end at readings 101 through 105. Reading 105 produces the first estimate. There is one new value every five readings. The rate mean weights both endpoints by one half. Identity, order, receipt time, capture error, bounds, continuity and health must remain valid. A bad sample or gap ends that run. The caller polls `check(now_ms)` between samples and tests `current(launch.key, now_ms)` on the latest result. A measurement expires by 100 ms and earlier on a missed receipt. One instance accepts up to 100 completed blocks. Experiments longer than five seconds extrapolate the training horizon.

The zero and launch checks assume real evidence of rest. The sensor metadata cannot establish that the wires are correct, both rear wheels were measured, two clock epochs describe the same time or the IMU was aligned. A sign reversal with plausible timing is particularly dangerous. Keep this observer passive. The optional `spread` output is a magnitude score with no guarantee of coverage. Treat speed, wheel counts and the resulting position as dependent evidence.

## Reproduction

Start with the [mobility corpus](../rover_dynamics/README.md) under `run/drives`. Use Python 3.11, NumPy 1.26.4, MuJoCo 3.3.7, PyTorch 2.8.0 and pytest. On the CPU reference run, limit numerical threads before starting Python.

```sh
export PYTHONPATH="$PWD/experiments:$PWD/ros2_ws/src/rover_replay"
export VECLIB_MAXIMUM_THREADS=1 OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 MKL_NUM_THREADS=1
r=run
parts="reference lag slippery curbs compound"
for p in $parts
do
  python -m rover_dynamics.episodes "$r/wheel-extra/$p" "$p" 2048 --seed 563883
  python -m rover_dynamics.episodes "$r/wheel-fresh/$p" "$p" 1024 --seed 831557
done
python -m rover_dynamics.episodes "$r/wheel-fresh/test" test 2048 --seed 831557
python -m wheel_localization.tapes "$r/drives" "$r/drives-tapes" fit dev calibration test $parts
python -m wheel_localization.tapes "$r/wheel-extra" "$r/wheel-extra-tapes" $parts
python -m wheel_localization.tapes "$r/wheel-fresh" "$r/wheel-fresh-tapes" test $parts
for fault in skip_zero radius gyro_delay yaw_drift flipped
do
  python -m wheel_localization.tapes "$r/wheel-fresh" "$r/wheel-fresh-tapes" test --fault "$fault"
done
python -m wheel_localization.train "$r/drives-tapes" "$r/wheel-extra-tapes" "$r/wheel-net" ridge point temporal mixed
python -m wheel_localization.evaluate "$r/drives-tapes" "$r/wheel-fresh-tapes" "$r/wheel-net" "$r/wheel-score.json"
python -m wheel_localization.export "$r/wheel-net" ros2_ws/src/rover_replay/rover_replay/profiles/local-motion-1.json --verify
python -m wheel_localization.parity "$r/wheel-net" "$r/wheel-fresh-tapes" "$r/wheel-parity.json"
python -m wheel_localization.parity "$r/wheel-net" "$r/wheel-fresh-tapes" "$r/wheel-times.json" --timing
python -m pytest -q experiments/wheel_localization ros2_ws/src/rover_replay/test/test_{local_motion,rate_stream}.py
```

Use `--verify` on the generation, fit and evaluation commands to regenerate the bytes. Timing verification recomputes estimates and statistics against the saved durations. Keep a different destination for a second timing run or a GPU fit. A new fit on another platform may differ numerically. Preserve the installed reader until a separate comparison supports changing it.
