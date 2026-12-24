# Action-conditioned prediction from camera motion

[Controlled results](RESULTS.md) · [Protocol](PROTOCOL.md) · [Review a recording](../../tools/rover_lab/forecast.md) · [Controller comparison](../camera_tracking/README.md)

The trained model takes two seconds of issued requests, estimated ground-relative translation and measured angular velocity. Given proposed controls, it predicts planar motion at 100 ms intervals. One history can condition many proposals. The forecast includes actuator lag and response still in flight when the proposal begins. It has no image synthesis, localization authority or control transport.

## Use the pinned model

Use Python 3.11 and NumPy 1.26.4 with the experiment and replay directories on the Python path. See the [recording tool](../../tools/rover_lab/forecast_review.py) for the end-to-end reader with OpenCV. The following is its numerical core, once the synchronized measurements and proposals have been prepared.

```python
from visual_response import profile, response, window

# Floating NumPy arrays with shapes (1, 20, 2) and (1, 20, 3).
history = window.History(requested_mps, body_mps_radps)
learned = profile.load().condition(history)
identified = response.condition(history)
# proposals has shape (number_of_candidates, horizon, 2).
candidate = learned.predict(proposals)
comparison = identified.predict(proposals)
```

The request channels are left and right m/s. Motion is measured interval-mean forward, left and yaw velocity in m/s, m/s and rad/s. A candidate contains 1–30 future side pairs. The final ten steps of the training series are at zero demand. The exercised controller queries 20. Each `path` is relative x, y in metres and continuous yaw in radians at the end of each interval. Each `twist` is the corresponding mean body motion. Treat externally changing terrain, delays and loads as possible model mismatch. Do not propagate the same context across a new observation or an unknown interval.

## How the model works

1. [Simulate](record.py) each mechanical history. Render camera pairs and body rates only before the decision. [Reduce](samples.py) the measurements with the fixed no-encoder observer. Keep wheel signals and body truth separate for controls and evaluation.
2. [Estimate](response.py) two effective body responses by integrating first-order kernels over each camera interval. The bank estimates transport delay, response time and gain. Previous requests can still affect the first predicted steps.
3. [Encode](features.py) the history and recent fit statistics. [Learn](network.py) a recurrent correction, a bank of conditional linear filters or a time-dependent residual with dilations of 1, 2, 4 and 8 intervals. The forward and mirrored views share parameters. No output step can see a later proposed control.
4. [Check](train.py) the portable implementation on development predictions, [choose](evaluate.py) by development error and [export](profile.py) the selected reader. The training framework is absent from the inference path.

## Rebuild

Use the [camera setup](../visual_motion/README.md#reproduce) to produce `wheel-net`, `camera-gate` and `vision-select.json`. Use the [response experiment](../response_study/README.md#reproduction) to produce `response` and `response-models/hybrid`. Preserve the environment and one numerical thread when checking exact output. In the repository root, with those inputs under `run`, run

```sh
export PYTHONPATH="$PWD/experiments:$PWD/ros2_ws/src/rover_replay:$PWD/ros2_ws/src/perception"
export VECLIB_MAXIMUM_THREADS=1 OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 MKL_NUM_THREADS=1
r=run
a="$r/vision-response"
s="$r/vision-samples"
m="$r/response-camera"
c="$r/response-choice.json"
parts=$(python -c 'from visual_response.record import PARTS; print(" ".join(PARTS))')
python -m visual_response.record "$a" $parts
python -m visual_response.samples "$a" "$r/wheel-net" "$r/camera-gate" "$r/vision-select.json" "$r/response" "$s" $parts
python -m visual_response.train "$s" "$m" recurrent linear dynamic
python -m visual_response.evaluate "$s" "$m" "$c"
python -m visual_response.evaluate "$s" "$m" "$c" --earlier "$r/response-models" --score "$r/response-camera.json"
python -m visual_response.profile "$s" "$m" "$c" experiments/visual_response/camera-response-1.json --verify
python -m pytest -q experiments/visual_response tools/rover_lab/test_forecast_review.py
```

The commands use POSIX shell word splitting. Each step accepts `--verify` to recompute existing outputs. The full set contains 30,720 simulations. Generation, reduction and fitting can be split across different partitions or model names. The CPU recipe uses deterministic training. For a separate comparison use `train --device cuda` with an appropriate PyTorch installation and a different output root. A different runtime can give different numerical results. Keep the camera model and all training and evaluation identities with the output. The current profile loader checks the exact model and reader contract.
