# Compare the two camera rates on a recorded drive

[Recordings](visual.md) · [Import a bag](sensor_bag.md) · [Mount check](camera_setup.md) · [Test results and limits](../../experiments/keyframe_motion/RESULTS.md)

Use [keyframe_review.py](keyframe_review.py) to compare the selected five-pair-per-second filter with the ten-pair-per-second reference. The [packaged model](../../experiments/keyframe_motion/profile.py) uses NumPy and OpenCV. Training, simulation, ROS and compiled extensions are unnecessary for replay. Every input must satisfy the joined stereo recording contract, including timestamps for images the filter will skip. A different declared camera calibration is refused. This is an experimental rig.

From the repository root with the [laptop dependencies](../../experiments/ground_motion/README.md), run

```sh
export PYTHONPATH="$PWD/experiments:$PWD/ros2_ws/src/rover_replay:$PWD/ros2_ws/src/perception"
d=run/short-outage
python tools/rover_lab/make_visual_fixture.py "$d" --layout none --variant gap
python tools/rover_lab/keyframe_review.py "$d" "$d/review.json" --with-dual
python tools/rover_lab/keyframe_review.py "$d" "$d/review.json" --with-dual \
  --reference "$d/reference.json" --score "$d/score.json"
```

Only the fixture line needs the simulator. Substitute a completed joined recording for `d` to use measured data. Omit the last command in the absence of a separate time-matched pose reference. Repeat either review command with `--verify` to check an existing output. Keep `--with-dual` consistent. Scoring reconstructs the original review before reading the separate poses.

* Both readers consume every block of commands and body angular rates. Neither consumes wheel measurements. The 5 Hz reader uses the first stereo pair and the even slots. Its state carries a position offset through the slots in between. A large change on reacquisition is a position update and cannot be interpreted as a measured velocity.
* `lost` lists absent input images. `lost_scheduled` keeps only absent camera opportunities for the lower rate, including launch. `unsupported` counts post-launch scheduled estimates with no usable edge. The three counts need not match. A returned frame can still lack a usable match. Observe the short and one-second contributions, their start indices, support flags and the small learned residual in each block.
* `endpoint` is present only for synthetic recordings of exactly 50 intervals. It includes two calibrated radii, the longest run of unsupported scheduled updates and explicit support flags. Four lost observations at 5 Hz trigger `scheduled_image_loss` even though `unsupported_one_second` can remain false. A different height alone broke coverage. A narrow radius cannot certify a real position.
* The outputs never authorize driving. Keep the [targeted model](low_progress.md) as the comparison for the current steering studies. The lower-rate model missed the ordinary-motion accuracy requirement.

## Repeated check on one motion

The same synthetic low-progress example (draw 357) was replayed with zero and six recorded wheel channels. Here are horizontal endpoint distances after five seconds in mm.

| View | 10 Hz targeted | 5 Hz keyframes | Unsupported at 5 Hz |
| --- | ---: | ---: | ---: |
| Nominal | 7.5 | 22.9 | 0 |
| Stripes | 22.5 | 14.2 | 0 |
| Weak texture | 50.3 | 18.2 | 0 |
| Blur and misregistration | 49.9 | 5.0 | 0 |
| Eight missing pairs | 84.0 | 15.4 | 4 |
| Complete loss | 1,433.3 | 1,433.3 | 25 |

Both layouts had the same distances. Separate synthetic imports of the nominal and eight-missing recordings reproduced the results. These fourteen checks share one underlying motion. Use [the independent comparisons](../../experiments/keyframe_motion/RESULTS.md) for the population results.
