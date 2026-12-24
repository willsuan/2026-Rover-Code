# Where did the rover move and what did the model predict?

[Inputs](sensor_bag.md) · [Reader](low_progress.py) · [Tracking study](../../experiments/slip_recovery/RESULTS.md) · [Forecast study](../../experiments/progress_response/RESULTS.md)

Use this diagnostic when a sustained side request and the observed motion disagree. It replays a short recording and compares **five position estimates** and **six forecasts**. The two scores answer separate questions. An estimate can track the rover closely and still make a large error on its next turn. No component calls a vehicle, publishes a command or authorizes driving.

## One example

Start from the repository root with a [joined recording](sensor_bag.md). Use Python 3.11 and the [replay dependencies](requirements.txt). A simulation install is only required to generate a new synthetic fixture. The numerical models run without a training framework. Use an independent pose source only after saving the predictions.

```sh
export PYTHONPATH="$PWD/experiments:$PWD/ros2_ws/src/rover_replay:$PWD/ros2_ws/src/perception"
lab=tools/rover_lab
python "$lab/low_progress.py" "$d/join" "$d/progress.json"
python "$lab/low_progress.py" "$d/join" "$d/progress.json" --reference "$d/reference.json" --score "$d/scores.json"
```

Here `d` is the directory used by the bag example. For an existing [direct fixture](forecast.md) use its folder in place of `"$d/join"`. Add `--verify` to repeat against existing output. An optional `--accelerated` on both calls selects the [C++ floor alignment](../ground_alignment/README.md). Use a separate output path. The report records the implementation.

Inputs need four to ten seconds of completed 100 ms blocks. Every block must contain the same recorded left and right speed requests in all five 20 ms rows. The reader requires the exact nominal image calibration, a common clock and a checked stationary gyro interval. Gaps must occupy their actual slots. Both six-channel and no-encoder rate logs are accepted for comparison. Even in a six-channel log the selected models see only requests, rectified camera measurements and the gyro. Check wheel disagreement separately in [rate review](rates.md). Never reinterpret motor duty as measured speed.

## Read the evidence

1. Inspect `lost_frames`, `missing` and the tracking `blocks`. A missing exposure can invalidate both adjacent motion intervals. The new observer masks unavailable camera terms. With neither available its translation is exactly the command model's estimate. Its weights have rows for command, ground and stereo in that order and columns for forward and lateral speed. These weights are internal coefficients, not probabilities of correctness.
2. In the score, `methods` describes drift relative to the initial body frame. `local` is the command model with gyro, `floor` the ground measurement with command fallback and `stereo` the preceding stereo gate. `previous` and `targeted` use both optical estimates. Only the last was trained on deliberately selected low-progress episodes.
3. The forecast `windows` are relative to the chassis after `completed` intervals. Each has 20 past intervals and 20 actual future requests. Positions use forward x, left y in metres and yaw in radians. The post-query measurements are excluded. The forecast models retain the exact preceding stereo history used at training time. They do not silently take the new targeted observer as input. The three progress variants reduce predicted positive forward speed. `predicted_fraction` is a fitted coefficient, with no interpretation as a probability of getting stuck.
4. `forecasts` in the score reports the mean and maximum translation miss and mean wrapped heading error at steps 1, 5, 10 and 20. `worst_origin` locates the first window reaching the largest error. Scoring regenerates the entire prediction and checks it against the file before opening the pose reference. Only actual recorded requests have outcomes. The reference start is subtracted from each reference path so the forecast score excludes accumulated position drift.
5. `scale_m` and `scale_mps` are raw network outputs. The separate diagnostic radii use calibration from simulation only, and are omitted on field recordings, missing pairs or a length other than 50 blocks. The endpoint radius applies to the targeted five-second estimate. The path radii correspond to the eleven overlapping queries on a complete five-second drive. Even wide radii missed some synthetic trajectories. Do not use them as a clearance or speed limit.

## Development replay of drive 357

The earlier [failure](forecast.md#failure-example) motivated the new study. The six rows share one mechanical drive. Tracking columns show final planar error in mm after five seconds. Forecast columns show the mean of eleven two-second planar errors in mm. This replay uses the selected single checkpoints.

| Appearance | Previous tracking | Targeted tracking | Earlier recurrent forecast | Persistent forecast | Persistent with floor |
|---|---:|---:|---:|---:|---:|
| Clean | 39.3 | 7.5 | 1002.5 | 116.8 | 164.6 |
| Stripes | 346.9 | 22.5 | 1074.2 | 993.8 | 478.0 |
| Dust | 101.0 | 50.3 | 1008.6 | 127.6 | 144.4 |
| Soft focus | 86.5 | 49.9 | 1007.7 | 115.9 | 162.6 |
| Gap | 64.1 | 84.0 | 1015.5 | 151.2 | 144.0 |
| No images | 1433.3 | 1433.3 | 1065.7 | 1025.6 | 1036.0 |

All six presentations were replayed in both recorded layouts. Two more copies went through the ROS 2 bag importer. Both alignment implementations repeated the predictions and scores on those 14 inputs, and the 14 pairs of reports agreed exactly apart from the implementation flag. The two imported examples also passed without ROS, MuJoCo, SciPy or PyTorch installed in the reader environment. This exercises the data path. It does not validate a physical camera mount or controller.
