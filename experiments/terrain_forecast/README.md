# Does seeing the ground improve a forecast?

This is an offline experiment about predicting the effect of terrain on a six-wheel rover. It tests a limitation of action-conditioned motion models. Identical recent motion can lead to different outcomes when one side reaches an obstacle.

## Matched experiments

[Generate a trial](fork.py) by sampling the four actuator gains, motor dynamics, payload and contact model from the [six-wheel simulation](../rover_dynamics/README.md). Reproduce the same two seconds of past actions on flat ground, with a left obstacle, and with its mirror on the right. Extra terrain is beyond reach during this prefix. Reject any group whose integration state or observed history differs between the three branches.

Each branch uses the same future command plan for two seconds. For ranking, try seven steering profiles from exactly the same point. Restore the integration state, warm start, delayed command queues and upstream velocity state for every plan. Compare results to running the complete request history from rest in the [tests](test_stereo.py). The simulator alone has access to contact loads, pose labels, obstacle definitions and payload.

A motion-only model receives the same input three times. Disparity is the only additional observation for the vision experiment. A result on these flat and rectangular fixtures cannot establish behavior on real rocks, deep soil, wheel ruts or slopes.

## Camera

[The simulator](sensor.py) uses the existing [forward camera fixture](../../ros2_ws/src/rover_replay/rover_replay/ground.py), nominally 384 × 240, 218 px focal length and 30° downward pitch. Treat these as placeholders. It samples every second pixel and retains the original disparity units. The left optical centre is 80 mm forward and 344 mm above the free base origin. The simulated baseline is 120 mm.

* Ray-cast against the current articulated geometry and the terrain on both sides. Reject misses, self-occlusions between eyes and projections outside the right image. The rover hull blocks part of the view.
* Add a fixed mount perturbation, systematic disparity bias, random noise, holes and speckles. Reuse the same random draws across siblings to isolate the terrain change. Round disparity to sixteenths of a pixel and encode missing data as zero.
* The observer gets a 120 × 192 unsigned 16-bit disparity image. It cannot access the simulator's intersection labels. Synthetic disparity represents sensor errors at the output of a matcher. It omits image texture, motion blur and matching failures specific to an actual stereo system.

## Build

Use Python 3.11, NumPy 1.26.4, MuJoCo 3.3.7, OpenCV 4.11 and pytest. The camera imports a shared perception type. Run from the repository root.

```sh
export PYTHONPATH="$PWD/experiments:$PWD/ros2_ws/src/rover_replay:$PWD/ros2_ws/src/perception"
python -m pytest -q experiments/terrain_forecast
for spec in fit:12288 dev:1024 test:2048 high:768 degraded:768 ranking:512 combined:384
do
  part="${spec%:*}"
  count="${spec#*:}"
  python -m terrain_forecast.corpus run/terrain "$part" "$count"
done
```

The [paired corpus](corpus.py) has 17,792 independent groups and 69,504 simulated outcomes. Only complete groups belong in an evaluation. Repeat an identical generation command to resume an interrupted run. Append `--verify` for a fresh simulation and byte comparison. Each split has its own random stream. Only fit and development results may influence parameters or thresholds. Store data and weights outside the repository.

| Split | Physical intervention | Stereo | Plans per branch |
| --- | --- | --- | ---: |
| fit, dev, test | 24–90 mm raised obstacle and level control | Ordinary | 1 |
| high | 93–128 mm obstacle and level control | Ordinary | 1 |
| degraded | Ordinary heights | Higher noise, holes and calibration errors | 1 |
| ranking | Ordinary heights | Ordinary | 7 |
| combined | Higher obstacles | Degraded | 7 |

An obstacle in view need not be touched by any wheel. Retain misses and unsuccessful crossings. The shared actuator state is never a neural input. Fixed future controls make this an open-loop comparison. Each unique plan has its own reference rollout, so ranking can be assessed without guessing what would have happened under an unexecuted action.

## From a depth frame to a terrain preview

The observer receives no ground mask or camera pose from the scene. [The projection](preview.py) unprojects disparity using nominal intrinsics and mounting parameters, excludes nearby chassis returns geometrically and fits a local plane by five robust reweighting passes. The plane determines horizontal axes and relative height. A 5 cm grid covers x from 0.50 to 3.10 m ahead and y from −1.20 to +1.20 m to the left. Each cell stores median height and observation weight separately. Sparse cells stay unknown. Poor plane fits and empty frames return an explicit reason.

[Track sampling](tracks.py) uses approximate horizontal tire positions from the nominal suspension. The motion predictor estimates the midpoint of each interval under the planned controls. Sample a 5 × 3 stencil around each of the six projected tire centres using the height field at the **start** of the forecast. A bilinear blend weights only observed neighbours and preserves a separate indicator for weak or absent support. The actual future wheel positions are withheld.

The grid is a local observation for predictive modelling. It cannot see through the chassis, provide rear coverage or certify terrain as traversable. Zero height with zero weight means unknown.

## Compare against a recalibrated motion model

Use the trained, held-fixed [local response model](../rover_dynamics/PROTOCOL.md) as a common starting point. [Camera projection](dataset.py) feeds only recent actions, wheel and yaw observations, intended requests and initial disparity into feature generation. The result keeps all three branches and all candidate plans together. Cache construction pairs these features with independent labels afterwards.

```sh
python -m terrain_forecast.dataset run/terrain run/mobility/adaptive run/preview fit dev test high degraded ranking combined
```

The [linear baselines](linear.py) both fit corrections to the predicted body twist. One has only time, action and motion features. The other includes weighted height samples at the wheels and their recent history. Neither sees the future reference when predicting. Zero stereo support leaves the vision-assisted forecast at the motion-only estimate until a wheel track enters view. This fallback is a mathematical prediction, never a declaration of free space.

## Learn a terrain correction

The [recurrent predictor](network.py) applies a shared encoder to the same 5 × 3 height and observation samples at each projected tire. For each 100 ms interval it combines the six encodings with the motion prior and intended controls. A forward recurrent unit corrects the body twist and predicts an auxiliary estimate of tilt magnitude. Planar integration starts at the common observed pose. The camera data are fixed at the initial time. New views during the maneuver are withheld.

The ordinary objective scores the full path, two-second endpoint, body velocity and tilt. In the paired version, an additional term scores the difference between each obstacle branch and its own level control. A branch label can affect the fitting loss. It never enters the predictor. Keep siblings together during shuffling and left-right reflection. The `--blind` variant removes the camera features and the paired term for a sensor ablation. The `--paired 0` variant retains vision with only ordinary supervision.

```sh
python -m terrain_forecast.train run/preview run/wheels/paired
python -m terrain_forecast.train run/preview run/wheels/ordinary --paired 0
python -m terrain_forecast.train run/preview run/wheels/blind --blind
```

Use PyTorch 2.8.0 for training. Exported weights are numerical arrays. The [CPU implementation](predict.py) requires the identity of the exact motion model that produced the projections. Forecasts without any track support fall back to the prior path and expose an empty support mask. Tilt is an auxiliary network output. The observer must inspect support and the original evidence separately.

For the fixed settings, matched evaluation and plan selection, see the [comparison protocol](PROTOCOL.md). The short example above uses the training defaults. The evaluation protocol fixes the architecture and horizon separately.

## Reuse one observation for many plans

[The CPU observer](observer.py) avoids repeating local system identification, stereo projection and plane fitting for each candidate. It uses NumPy and has no actuator interface. The nominal camera geometry and disparity units above must match. The input is an already synchronized observation. A data adapter must check the clock, calibration and source before constructing it. The observer cannot recognize a stale array by its contents.

```sh
python -m terrain_forecast.observer run/preview run/wheels/height
```

```python
from rover_dynamics.predict import Model as Motion
from terrain_forecast.observer import Observer, Linear
from terrain_forecast.predict import Model as Wheel

motion = Motion.load("run/mobility/adaptive")
linear = Linear.load("run/wheels/height", base_model=motion.identity)
network = Wheel.load("run/wheels/paired", base_model=motion.identity)
# history holds one two-second window. disparity is uint16[120,192].
# plans is float32[alternatives,20,2], with 1 to 256 alternatives.
scene = Observer.capture(motion, history, disparity)
simple = scene.forecast(plans, linear)
recurrent = scene.forecast(plans, network)
```

Each result contains the estimated path, motion-only prior and support fraction per interval and wheel. The fraction measures how many stencil samples had usable stereo estimates. It is neither a probability of traversability nor confidence in the path. Inspect the reason for a failed observation, the full support array and the per-plan `unsupported` flags. With no measured support over the whole path, both vision models keep the prior exactly. Always ignore auxiliary tilt where there is no evidence. The linear export uses training data only. It contains the coefficients and their provenance.

See the [frozen comparison](PROTOCOL.md) and [held-out accuracy, decisions, contact counts and CPU timings](RESULTS.md). The results are conditional on the simulated rig, terrain and camera.
