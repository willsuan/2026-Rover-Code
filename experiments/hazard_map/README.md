# Estimating the extent of low obstacles

A stereo pair often sees the near face of a rock and very little of the top. A route based on those few cells can pass through the rest of the rock. The experiment compares a conventional height grid, geometric interpolation and two learned spatial models on stationary stereo bursts. [Held-out results](RESULTS.md) · [Protocol and metrics](PROTOCOL.md) · [Downstream route study](../corridor_study/README.md)

## Evidence boundary

[The fixture](world.py) uses the placeholder chassis, binocular visibility and disparity sensor from [the terrain experiments](../terrain_forecast/README.md). Stationary poses and geometry labels stay on the generator side. The independently tested label function includes hidden terrain. Synthetic blocks, discs, domes and flat ground are short of the variety and optical difficulty of a real course.

[The projector](features.py) accepts exactly five arrays of rectified, unsigned 16-bit disparity in sixteenths of an original pixel. A zero code denotes missing data. Fuse repeated exposures by the median of nonzero values, requiring at least two. Fit the ground plane robustly from the reconstructed points. No measured pose, true calibration or privileged depth input is allowed.

Group measured points by level 5 cm cell. The 16 features include height order statistics and fractions over two fixed thresholds, return count, temporal support and dispersion, subcell offsets, a missing-data flag and grid coordinates. Cache half precision for training and use the same rounding before CPU inference. Keep full-precision geometric reference maps and labels separately. Model output has a metric height and a **ranking score**. Even a large score is not a calibrated probability. A filled-in edge is never evidence of sensor coverage.

## Run the comparison

Use the [pinned simulator and training environment](../rover_dynamics/PROTOCOL.md), OpenCV and the repository source on `PYTHONPATH`. Set `R` to a local output directory. There are no network calls, model downloads or devices.

```sh
export PYTHONPATH="$PWD/experiments:$PWD/ros2_ws/src/rover_replay"
export VECLIB_MAXIMUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1 OMP_NUM_THREADS=1
parts="fit dev test oblique corrupted"
python -m hazard_map.corpus "$R/hazards" $parts
python -m hazard_map.dataset "$R/hazards" "$R/hazards-cache" $parts
for k in context local
do
  python -m hazard_map.train "$R/hazards-cache" "$R/hazards-models/$k" "$k"
done
python -m hazard_map.evaluate "$R/hazards" "$R/hazards-cache" "$R/hazards-models" "$R/hazard-results"
python -m pytest -q experiments/hazard_map
```

Append `--verify` on each generation, fitting and evaluation command for a second computation. Exact comparisons require the same numeric stack and source files. Caches can resume from verified chunks. The evaluation output includes bit-packed contours, per-scene counts and paired intervals. Use `np.unpackbits(mask, axis=-1, count=52)` to recover 48 × 52 contours.

To exercise a shorter run, use a separate directory and `--seed 903127 --count 512` for both fit and dev generation. Use the same seed and `--count 96` for the three other partitions and `--epochs 8` for each fit. Do not mix main and pilot data.

## Numeric inference

```python
from hazard_map.features import project
from hazard_map.predict import Model

model = Model.load("run/hazards-models/context")
patch = project(disparities)
if patch.preview.reason:
    raise ValueError(patch.preview.reason)
estimate = model.predict(patch)
observed = patch.preview.field[1] > 0
```

CPU prediction uses numeric arrays, with serialized Python objects disabled. The measured ground preview is required alongside any predictions. The raw projector has no timestamp or identity information. For the recorded-data path, first use the [independent capture index](../../ros2_ws/src/rover_replay/STEREO_ASSOCIATION.md) and require a new observation before using an expired map. The model has never been calibrated against the team's mounted cameras.
