# Choosing a route from a single depth image

[Results](RESULTS.md) · [Study design](PROTOCOL.md) · [Fast projection and inference](../../tools/survey_native/README.md) · [Controller](../camera_tracking/README.md)

The test asks two different questions. Does looking back along rays improve the inferred outline of a low obstacle? Does that outline help a simulated rover reach a goal without hitting anything? A larger outline can prevent a collision or cause a needless refusal. Compare both endpoints.

## Inputs and limits

The projector accepts one rectified disparity image from [the simulated mount](../terrain_forecast/sensor.py). The 120 × 192 array stores unsigned 16-bit counts in sixteenths of an original pixel. Each sample represents pixel (2x+1, 2y+1) on the original 384 × 240 frame. Zero means missing. The outcome at a 50 mm grid location is high ground if the generating scene reaches 82 mm. Occluded cells are scored too. Only the measured rays can satisfy the planner's coverage check.

The one-shot models replace two temporal inputs from [the earlier experiment](../hazard_map/README.md). The control zeros both. The other models invert the fitted plane transformation and compare two candidate heights to the nearest depth samples. These are signed clues about visibility. They cannot prove that a location is clear. A missing plane yields no obstacle estimate and the simulated vehicle refuses departure. The driving comparison assumes the parked pose and a 100-sample stationary gyro calibration. Neither one disparity image nor a gyro calibration proves physical rest.

## Reproduce

Use the CPU environment from [the dynamics protocol](../rover_dynamics/PROTOCOL.md) with OpenCV. Run in a POSIX shell from the checkout and set `r` to a fresh directory **outside** the checkout. Reuse existing fit/dev sources and the five-frame context files when available. The following also shows how to generate them from scratch.

```sh
export PYTHONPATH="$PWD/experiments:$PWD/ros2_ws/src/rover_replay:$PWD/ros2_ws/src/perception"
export VECLIB_MAXIMUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1 OMP_NUM_THREADS=1
python -m hazard_map.corpus "$r/hazards" fit dev
python -m hazard_map.dataset "$r/hazards" "$r/hazards-cache" fit dev
python -m hazard_map.train "$r/hazards-cache" "$r/hazards-models/context" context
python -m single_survey.cache "$r/hazards" "$r/survey-images" fit dev
for arm in measured rays local
do
  python -m single_survey.train "$r/survey-images" "$r/survey-models" "$arm"
done
python -m single_survey.select "$r/survey-images" "$r/survey-models"
python -m hazard_map.corpus "$r/survey-hold" test oblique corrupted --seed 773091
python -m single_survey.cache "$r/survey-hold" "$r/survey-images" test oblique corrupted
python -m hazard_map.dataset "$r/survey-hold" "$r/survey-five" test oblique corrupted
python -m single_survey.evaluate "$r/survey-hold" "$r/survey-images" "$r/survey-models" \
  "$r/hazards-cache" "$r/hazards-models" "$r/survey-five" "$r/survey-results"
```

Use the native libraries in [the corridor setup](../corridor_study/README.md) and [the visual motion environment](../visual_motion/README.md) for driving. Alternatively use `--portable` on both driving commands for a fresh NumPy comparison. Inputs and code are recorded in each recipe. Use the same environment for every part.

```sh
python -m single_survey.drive "$r/survey-models" "$r/survey-drives" single tuned learned
python -m single_survey.driving_score "$r/survey-models" "$r/survey-drives" "$r/survey-drive.json"
python -m pytest -q experiments/single_survey
```

Add `--verify` to repeat each generation, training, selection, evaluation, driving or scoring command from the same source. All numeric arrays are loaded with pickle disabled. Detection, driving and evaluation consume trusted local files. For a pilot use the sizes and sources in [the burst pilot](../hazard_map/README.md#run-the-comparison), including seed 903127 for all five parts and eight epochs for the burst model. Build the two one-image caches from those pilot sources. Append `--pilot` to the single_survey training, selection, evaluation and driving commands. That selects two training epochs and four drives per condition. A pilot cannot estimate the effect of the full training.

## Use the reference without training

```python
from pathlib import Path
from single_survey import select, project

doc, models, identifier = select.load(Path("survey-models"))
patch = project.patch(disparity)
coverage = patch.preview.field[1] >= 0.30
if patch.preview.plane is None:
    raise ValueError(patch.preview.reason)
maps = models[doc["selected"]].predict(patch)
```

`maps.raised` is a candidate contour and `maps.risk` is a ranking score. For a CU camera, first check intrinsics, mounting, stereo calibration, observation timing and disparity units. Device depth is not a drop-in equivalent. Keep an independent ground-truth survey and benchmark the target processor before choosing a profile.
