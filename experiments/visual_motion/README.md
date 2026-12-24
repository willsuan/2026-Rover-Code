# Passive stereo motion

[Design and controls](PROTOCOL.md) · [Results](RESULTS.md) · [Faster variants](FAST.md) · [Recorded input format](../../tools/rover_lab/visual.md) · [Recovery after loss](reacquire/README.md) · [Predicting a proposed drive](../visual_response/PROTOCOL.md)

This study estimates how far the chassis moved between two stereo exposures. The world model uses those measurements to predict what a new request would do. These are separate tasks. The camera model is a causal combination of geometric estimators and the [local motion model](../wheel_localization/README.md). It sees neither future images nor a ground-truth displacement.

## What to run

The [offline reader](../../tools/rover_lab/visual_review.py) loads a pinned [numerical profile](stereo-motion-1.json). It reads an issued-request series, optional wheel rates, a calibrated body gyro and rectified grayscale pairs. The example generator can produce each of six versions of the same difficult drive. [Follow the short replay](../../tools/rover_lab/visual.md) first. The rest of this page is for rebuilding the experiment.

* [Rendering](render.py) produces a stereo pair by intersecting camera rays with the terrain, obstacle boxes and the vehicle. [Acquisition](scene.py) also samples angular velocity and measured wheel rates. Each archive retains camera digests, the visible evidence, labels and refusal counts. It can regenerate the underlying pixels.
* [Geometry](geometry.py) carries the previous disparity map, tracks corners and solves for motion. [Alignment](photometric.py) refines rotation-constrained translation using brightness consistency. The [observer](optical.py) emits a validity mask and reasons even when no solver returns a velocity. [Inertial integration](imu.py) accounts for the actual roll and pitch estimated from the initial up vector and later angular increments.
* [Features](evidence.py) encode each proposal with its support, disagreement and local estimate. [Fusion](fusion.py) handles the fixed and learned variants. [Training](train.py) and [selection](evaluate.py) are independent from the [streaming path](online.py). [Reduced paths](lean.py) remove unused solvers before fitting new gates.
* Supply `Track.update` exactly five completed 20 ms requests, a six-sample gyro interval with shared boundary values and the current stereo exposure. Optional six-channel wheel readings also share the boundary. Pass `None` for an explicitly missing image pair. Never create synthetic repeated frames. The drive ends on any invalid required interval. The model is trained on 5 s trajectories. Long sequences, arbitrary clocks and different sensor poses are outside the training study.

## Reproduce

Start with the earlier [wheel study](../wheel_localization/README.md) and its `wheel-net` directory. Use Python 3.11, NumPy 1.26.4, OpenCV 4.11, MuJoCo 3.3.7, PyTorch 2.8 and pytest. The local CPU run limited numerical threads. From the repository root in a POSIX shell, set `r` to the parent of the frozen wheel model.

```sh
export PYTHONPATH="$PWD/experiments:$PWD/ros2_ws/src/rover_replay:$PWD/ros2_ws/src/perception"
export VECLIB_MAXIMUM_THREADS=1 OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 MKL_NUM_THREADS=1
r=run
python -m visual_motion.archive "$r/vision" fit0 fit1 fit2 fit3 dev calibration
python -m visual_motion.train "$r/vision" "$r/wheel-net" "$r/camera-gate" constant point temporal corrected
python -m visual_motion.evaluate "$r/vision" "$r/wheel-net" "$r/camera-gate" "$r/vision-select.json"
python -m visual_motion.profile "$r/vision" "$r/wheel-net" "$r/camera-gate" "$r/vision-select.json" experiments/visual_motion/stereo-motion-1.json --verify
python -m visual_motion.fit_lean "$r/vision" "$r/wheel-net" "$r/lean-gate" gyro paired
python -m visual_motion.compare_lean "$r/vision" "$r/wheel-net" "$r/camera-gate" "$r/lean-gate" "$r/lean-dev.json" --timing "$r/lean-dev-ms.json"
python -m visual_motion.archive "$r/vision" test reference lag slippery curbs compound dust bands soft gap blind
python -m visual_motion.evaluate "$r/vision" "$r/wheel-net" "$r/camera-gate" "$r/vision-select.json" --score "$r/vision-results.json"
python -m visual_motion.compare_lean "$r/vision" "$r/wheel-net" "$r/camera-gate" "$r/lean-gate" "$r/lean-test.json" --test --timing "$r/lean-test-ms.json"
python -m visual_motion.bench "$r/vision" "$r/wheel-net" "$r/camera-gate" "$r/vision-check.json" --timing "$r/vision-check-ms.json"
python -m visual_motion.bench "$r/vision" "$r/wheel-net" "$r/camera-gate" "$r/vision-check-px.json" --pixels --timing "$r/vision-check-px-ms.json"
python -m pytest -q experiments/visual_motion tools/rover_lab/test_visual_review.py
```

Partitions can be generated independently. Use `--verify` to regenerate measurements, fit parameters, rescore or check streaming results against their original bytes. For a fresh timing run change only the path after `--timing`. Host durations are excluded from numerical identity. OpenCV kernels, BLAS, simulator and training versions can affect bitwise agreement across machines. Keep the locked profile for comparison. Do not silently update it after a different fit.

## Replay the difficult texture cases

`python -m visual_motion.challenge --frames "$r/stripe-cases"` rebuilds 15 pairs of drives from the small [case list](stripe-cases.json) and the pinned camera model. Run again with `--verify` to check existing files. To check selection from a full run include `--from-results "$r/vision" "$r/wheel-net" "$r/camera-gate" "$r/vision-results.json"`. The case keys require the original versions and exact observations.

The set contains all 14 stripe errors above 80 mm with a radius no greater than 80 mm plus the worst stripe miss. Each has a control replay with the same simulated trajectory, gyro and commands on disordered texture. `inputs.npz` has 51 left and right images, 251 gyro readings, the initial up vector and 250 side requests. `review.json` contains the 50 causal estimates and fusion weights. Keep `reference.json` out of the observer. Load array data with `allow_pickle=False`. Compare a new estimator across all conditions, including fresh held-out recordings. The selected cases expose faults and cannot estimate their frequency.
