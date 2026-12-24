# Check camera motion with a recorded stereo rig

[Lab tools](README.md) · [Synchronized format](visual.md) · [Independent survey](camera_setup.md) · [Frozen comparison](../../experiments/stereo_odometry/window/DECISION.md)

This is an offline second opinion for a **fixed, rectified** stereo camera with a measured focal length, principal points and baseline. No motor output, wheel input, prior path, GPS, recurrent weights or motion commands enter the estimate. A camera affected by vibration, poor rectification, changing zoom, rolling shutter or movement relative to the body needs its own evaluation.

Run from the checkout with the [lab dependencies](requirements.txt). Set `DATA` to a synchronized recording directory, `REF` to a separate pose survey and `OUT` to a new output directory. Keep the survey out of the first pass.

```sh
export PYTHONPATH="$PWD/experiments:$PWD/ros2_ws/src/rover_replay:$PWD/ros2_ws/src/perception"
python tools/rover_lab/window_review.py "$DATA" "$OUT/review.json"
python tools/rover_lab/window_review.py "$DATA" "$OUT/review.json" --verify
python tools/rover_lab/window_review.py "$DATA" "$OUT/review.json" \
    --reference "$REF" --score "$OUT/comparison.json"
```

Synchronized mode requires the complete camera, rate and inertial manifests even though the latter two streams do not supply a velocity or rotation to the solver. This keeps sample identity, clock checks and the independently measured mount in the comparison. It masks rows below the declared image area and excludes patches that would cross that boundary. The initial measured up vector sets the scoring plane.

To inspect just the images, point at the directory containing the `rectified-stereo-v1` manifest and its pair files.

```sh
python tools/rover_lab/window_review.py "$DATA/frames" "$OUT/optical.json" --rectified
```

Standalone mode uses the entire image and only knows about delivered rows. A missing manifest entry cannot be identified as a skipped exposure. Explicit stale, uncertain or mismatched pairs are refused and clock resets latch out the rest of the run. There is no body calibration or score in this mode. Exclude vehicle pixels in the supplied rectification if they are visible. The two modes answer different questions.

## Reading the review

* Every transform maps **current points into the previous frame**, in metres. Multiply on the right in increasing slot order. Body increments conjugate the optical motion by the surveyed body-from-camera transform. This includes rotation about an offset camera.
* `original` is a two-time stereo fit. `rolling` shares landmarks over up to five image times and emits only the current estimate. A failed refinement retains the original increment, names its fallback and restarts the optimization. Both estimates share the same features. Their agreement does not prove accuracy.
* A missing frame breaks the intervals on both sides. If any pair or clock check fails, read `refused` and `connected` first. Each connected span has inclusive frame indices in its own local coordinates. Never compose through a break. An uncertain ordering, a separation above three seconds including clock error, or insufficient visual support clears the window. A corrupt synchronized manifest aborts review.
* Scoring independently regenerates the review, checks each reference time including times after a loss, and reports only the prefix that starts at launch and stays within the horizontal projection range. A broken prefix has a null terminal error. Use a position source independent of the instruments under review. The source label alone cannot establish independence.

## Regression examples

On one synthetic 50-interval drive the original and rolling endpoint errors were 16.7 and 14.6 mm in clean imagery, 28.5 and 20.1 mm under dust and 20.2 and 21.1 mm with bands. Eight missing images disconnected nine intervals. The weak-optics variant had insufficient features on all 50 intervals, even though the camera delivered every frame. The fully blind variant had no valid intervals. These cases verify reporting and show why a synchronized, independent observer still matters. They are alternate renders of the same drive.

## Faster replay

After the [optional build](../stereo_window/README.md), use `--accelerated` on **every** command in a comparison. The flag requires the compiled module. The optimizer and masked nearest-neighbor search then run together. The report records the Python and native implementation hashes. Keep a separate output for the default unoptimized observer. Accelerated calculations may differ in the last few digits. Validate a new system against the [per-increment and accumulated tolerances](../../experiments/stereo_odometry/window/PERFORMANCE.md) and explicitly compare rejected intervals before drawing conclusions about speed.
