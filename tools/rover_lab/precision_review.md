# Where the stereo trajectory came from

[Recording format](visual.md) · [Bag import](sensor_bag.md) · [Nominal rig](camera_setup.md) · [Selection](../../experiments/precision_motion/SELECTION.md)

Use [precision_review.py](precision_review.py) to replay a completed drive and see when the camera changes the estimated position. The reader uses the recorded commands and body gyroscope, with the initial stereo pair and the pairs at 200 ms intervals. Every exposure is checked against the recording clock. Wheel rates are validated when present. The estimator never consumes them. The output is a passive comparison with `approval` always false.

Run from the repository root with [the laptop dependencies](../../experiments/ground_motion/README.md). Only generating a fixture needs the simulator. To use a completed drive, set `d` to its directory and omit the fixture line.

```bash
export PYTHONPATH="$PWD/experiments:$PWD/ros2_ws/src/rover_replay:$PWD/ros2_ws/src/perception"
d=run/precision-outage
python tools/rover_lab/make_visual_fixture.py "$d" --index 357 --variant gap --layout six
python tools/rover_lab/precision_review.py "$d" "$d/precision.json" --with-dual
python tools/rover_lab/precision_review.py "$d" "$d/precision.json" --with-dual --verify
python tools/rover_lab/precision_review.py "$d" "$d/precision.json" --with-dual \
    --reference "$d/reference.json" --score "$d/precision-score.json"
```

Keep the same options for every invocation. `--with-dual` includes the earlier ten-pair-per-second estimate. `--native` selects the [compiled alignment backend](../ground_alignment/README.md). Omit scoring if the independently timestamped reference is absent. When scoring, the tool reconstructs the review byte for byte before opening the reference.

## Read the trace

* `frame` identifies the exposure and bound on clock error. `scheduled` is false on intervening 100 ms blocks. `delivered` indicates a scheduled pair reached the reader. `match_age_ms` and `pair_age_ms` distinguish recent images from recent usable matches. An unknown age is null.
* `matches` lists each older anchor, separated by either the time since the previous usable input or one second. Inspect broad and direct displacement estimates and their weights. An invalid edge has no displacement. The prior and all match weights sum to one. The fusion model can also apply a bounded learned residual.
* `lost` counts absent pairs on the original schedule, `lost_scheduled` keeps the absent keyframes and `unsupported` lists the post-launch scheduled blocks without a valid edge. A reacquisition correction is a position update. Do not infer velocity from an abrupt jump at that instant.
* `simulated_radius_m` is only populated for a 50-block synthetic comparison. It contains three diagnostics, fixed, elapsed-time and recurrent. The score identifies the first miss and maximum excess for each. A recording of any other length or declared recorded origin receives null radii. The same synthetic length does not guarantee the same calibration distribution. No radius is a physical buffer.

On the illustrative gap above, four scheduled updates were lost. Block 18 matched block 8. The new reader ended 4.1 mm from the reference but reached an error of 92.8 mm during the sequence. The earlier targeted estimate ended 84.0 mm away. These values describe one repeated synthetic example. Compare the full distributions before interpreting the model's usefulness.
