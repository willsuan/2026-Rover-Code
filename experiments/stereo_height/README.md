# A terrain estimate from one camera pair

[Results](RESULTS.md) · [Image and driving protocols](PROTOCOL.md) · [Timing protocol](PERFORMANCE.md) · [Earlier depth model](../single_survey/README.md)

**Question.** Can we recover edges that stereo matching moved? The same calibrated pair supplies a point cloud and an independent check at five candidate heights. At each height the model compares the two images where a point would have projected. Textureless areas supply little information. An occluded cell may still be predicted as raised, but it can never gain measured support from the network.

This is an offline simulation instrument. It expects the [specific simulated optics](measure.py), including scale, lens centers, stereo order, rectification and orientation. Its thresholds are experimental. A different camera or resizing convention can invalidate the geometry. No model here can infer mechanical rest or authorize a command.

## Inference

Use the [small Python environment](../../tools/offline/README.md) and a verified model folder. Set `PYTHONPATH` to include `experiments`, `ros2_ws/src/perception` and `ros2_ws/src/rover_replay`. The reference path and the fixed graph path do not load the physics engine, PyTorch, ONNX Python or ROS. The compiled path needs the [C++ projector](../../tools/survey_native/README.md) plus the selected graph bundle.

```python
from pathlib import Path
from stereo_height.runtime import Pipeline

review = Pipeline(Path("height-models"))
# pair is an unmodified uint8 array shaped (2, 120, 192), left eye first.
result = review.run(review.selected, pair)
if result.reason:
    print("No survey", result.reason)
else:
    print(result.measured.sum(), "cells with measured support")
    print(result.raised.sum(), "cells predicted above the height threshold")
```

With `Pipeline(Path("height-models"), Path("height-graphs"))`, pass `mode="checked"` to enable the accelerated path. A near-threshold graph decision triggers a fresh reference pass from both images. One instance per worker. A false element in `raised` is insufficient evidence of clear terrain. Keep the measured mask and refusal reason with the prediction.

## Reproduce

Use a fresh directory `r` outside the checkout. From [the prior study](../single_survey/README.md) retain `survey-models`, which must include the selection record and all three models. Use [the full offline environment](../../tools/offline/README.md) for the commands below. Put the checkout paths and native extension folders on `PYTHONPATH`. Limit BLAS and OpenMP to one thread. The training code sets its own CPU thread count. Use a consistent OpenCV version and host for numerical comparisons.

```sh
python -m stereo_height.capture "$r/height-pairs" fit dev
python -m stereo_height.cache "$r/height-pairs" "$r/height-cache" fit dev
for arm in depth reduced agreement
do
  python -m stereo_height.train "$r/height-cache" "$r/height-models" "$arm"
done
python -m stereo_height.select "$r/height-cache" "$r/height-models"
python -m stereo_height.capture "$r/height-pairs" test oblique degraded unshaded blank
python -m stereo_height.cache "$r/height-pairs" "$r/height-cache" test oblique degraded unshaded blank
python -m stereo_height.evaluate "$r/height-pairs" "$r/height-cache" "$r/height-models" \
  "$r/survey-models" "$r/height-results"
```

Only the captured arrays, derived measurements and numeric weights move from one stage to the next. No serialized Python object is loaded. Each study directory is write-once. Append `--verify` to each command to repeat the computation and compare its bytes to the previous result. The evaluation checks the original label grids, repeated layouts and measured support, then writes packed masks and per-scene metric counts alongside the aggregates.

```sh
python -m stereo_height.drive "$r/height-models" "$r/survey-models" "$r/height-drives" \
  single tuned frozen depth reduced agreement
python -m stereo_height.driving_score "$r/height-models" "$r/survey-models" \
  "$r/height-drives" "$r/height-drive.json"
python -m stereo_height.export "$r/height-models" "$r/height-graphs"
python -m stereo_height.parity "$r/height-pairs" "$r/height-models" "$r/height-graphs" \
  "$r/height-results" "$r/height-parity.json"
for pass in 1 2
do
  python -m stereo_height.timing "$r/height-pairs" "$r/height-models" "$r/height-graphs" \
    "$r/height-time-$pass.json"
done
python -m pytest -q experiments/stereo_height
```

Drive conditions may run independently. Use `--parts test` to isolate a subset before the complete comparison. Append `--portable` on both driving commands to produce a separate NumPy run. A timing audit repeats every decision with the original saved durations. The second run measures wall time again. A `--pilot` run requires separate pilot directories, including `single_survey` pilot models. It exercises the pipeline with different seeds and much smaller data.
