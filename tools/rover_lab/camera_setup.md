# Check a camera setup against two independent references

[Recording schema](visual.md) · [Rig survey](../../ros2_ws/src/rover_replay/README.md#experimental-mount-survey) · [Stationary floor comparison](../../experiments/ground_motion/MOUNT.md) · [Normal residual model](../../experiments/ground_motion/CONSENSUS.md)

A rig can look correct on level ground and still localize a target in the wrong place. [The reader](camera_setup.py) compares the first observed stereo pair with a predicted horizontal floor. It can also compare the declared optical transform against a separately fitted target survey. No result changes a calibration, commands a device or declares hardware ready.

## Try a hidden change

The [synthetic generator](make_setup_fixture.py) needs the [motion experiment dependencies](../../experiments/ground_motion/README.md). The reader needs Python 3.11, NumPy 1.26.4 and OpenCV 4.11. From the repository root run

```sh
export PYTHONPATH="$PWD/experiments:$PWD/ros2_ws/src/rover_replay:$PWD/ros2_ws/src/perception"
for shift in nominal raised pitch yaw
do
  d="run/setup-$shift"
  python tools/rover_lab/make_setup_fixture.py "$d" --change "$shift"
  python tools/rover_lab/camera_setup.py "$d" "$d/setup.json" --level-surface --survey "$d/mount.json" --left-frame left-optical
done
```

Append `--verify` to both commands to recompute the same samples and review. Here are the measured results for the four versions of drive 357. All include the ordinary small mounting perturbation for that example. The extra perturbation changes rendering and the separate target experiment. It does not reach the declared transform.

| Shift | Above limit out of four plane tests | Survey translation along up | Survey yaw component | Point change at 1 m | At 3 m |
|---|---:|---:|---:|---:|---:|
| Nominal | 0 | −6.2 mm | −4.2 mrad | 8.3 mm | 25.9 mm |
| Lift 50 mm | 4 | +43.8 mm | −4.2 mrad | 51.5 mm | 68.2 mm |
| Pitch 45 mrad | 4 | −6.2 mm | −4.2 mrad | 41.8 mm | 116.3 mm |
| Yaw 80 mrad | **0** | −6.2 mm | +75.8 mrad | 64.2 mm | **193.3 mm** |

Point change is the norm of the difference between the two positions of a point on the principal ray at the specified axial depth. The report also includes the maximum across four corners at each depth. The rotation vector is expressed in base axes. A good survey can support a transform that differs substantially from the one currently in use. A fit with holds supplies diagnostic values only. The fit uses 16 numeric panels with independent perturbations and checks another eight. These observations are synthetic numeric correspondences. They do not evaluate target detection in clutter or the accuracy of a real surveying instrument.

## Review a local recording

* Supply a copy of the proposed [stereo, request and gyro recording](visual.md). The reader checks all required sensor messages and every delivered image digest. Only pair zero is eligible as the stationary floor observation. A missing stationary pair cannot be replaced by a later image.
* Specify `--level-surface` only for a witnessed stationary view of horizontal ground. The camera, optics and mount declaration must match the nominal fixture. Other configurations leave the plane section empty and still allow the independent survey. Software cannot infer standstill or assert level ground from these files alone.
* Optional `--survey` accepts an original `rectified-mount-v1` survey for the matching serial number, calibration, origin, resolution and intrinsics. It must use `base_link` as reference and `left_optical` for rays. Use `--left-frame` only to identify the recording's corresponding frame if the name differs. Confirm the axes physically. The option cannot transform points between frames. Reuse of a camera payload from this recording as a survey source is rejected. Source IDs cannot prove that survey measurements were independent.
* The four comparisons are semi-global stereo, tiled alignment, bounded tile voting and a normalized residual of that same vote. They share inputs and are correlated. Never count them as four independent confirmations. Each reports a discrepancy and a **synthetic** cutoff or explicit unknown. Ground slope, tire compression, loading, gain, artifacts and flex can all move a measurement. An unchanged view cannot rule out horizontal or yaw errors.
* Before using the measurements to decide whether to investigate a real installation, repeat the survey across lighting, payload, camera temperatures and suspension conditions. Retain the measured frame definitions, observation sources, held-out check groups and any warnings. The checked-in numbers are for offline comparison on the placeholder camera.

Version `stationary-review-2` adds a [distributed texture check](../../experiments/ground_motion/VISIBILITY.md). When a matching stationary pair and level-ground attestation exist, inspect `surface_support`. A blank surface, narrow edge, or texture in only one view can leave the plane evidence unavailable. The independent survey remains usable. A view with enough texture can still suffer from blur, ambiguous repetition or an unsuitable floor.
