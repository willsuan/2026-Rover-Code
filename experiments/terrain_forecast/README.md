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
