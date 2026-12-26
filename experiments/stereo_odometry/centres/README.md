# A subpixel symmetry test for the camera path

[Question and decision rule](PROTOCOL.md) · [Development and selection](SELECTION.md) · [Paired motion results](RESULTS.md) · [Previous exposure experiment](../exposure_transfer/README.md)

The sensor is a stereo pushcart from the [University of Toronto Devon Island traverse](https://asrl.utias.utoronto.ca/datasets/devon-island-rover-navigation/rover-traverse.html). The estimator sees only stereo images, the fixed camera model and increasing image times. It has no survey, disturbance labels, sun, tilt or initial orientation. A separate evaluation step rotates the estimated path into the measured launch frame.

## How to see a quarter pixel

Rotate a single image through 180°. A feature at `(x, y)` in a 512 × 384 image should be near `(511 − x, 383 − y)` after rotation. If the same detector adds a constant offset in both images, the two coordinates sum to the expected border **plus twice the offset**. No depth, motion estimate or pose reference is needed. This checks a detector's symmetry. An unknown constant in the camera calibration cannot be recovered by rotating an image.

[The check](parity.py) uses both eyes of 12 evenly spaced exposures from each development section. It detects up to 750 SIFT features on each image, using the existing square-root normalized descriptors. Accept only mutual matches with a distance ratio below 0.70 in each direction and no more than 3 pixels of rotational disagreement. Keep the closest match per rounded location in each image. Take coordinate-wise medians in images with at least 20 matches, then the median and 10th and 90th percentiles across images. Neither eye is matched against the other. Multiple scales and rotations of an exposure are correlated.

## What changes in the estimator

Each trial starts from the fixed **adaptive** camera in the exposure study. Its exposure decisions, timestamps and received pixel hashes must reproduce on every frame. A raw input in the table means a recorded scene without our light intervention, even if the adaptive processing itself changes an image.

| Camera | Change |
|---|---|
| Stock | Reproduce every archived observation of that reader |
| Rays | Subtract 0.25 detector-input pixels on each axis after matching |
| Patch | Also correct the locations used to measure disparity before solving for motion |
| Precise | Ask OpenCV for precise SIFT upsampling, leaving the reported coordinates alone |
| Opposite | Add 0.25 detector-input pixels after matching as a wrong-sign control |

Rays and Opposite preserve the complete correspondence bytes before the coordinate shift. Patch retains descriptor locations but changes where the original-size stereo patches are sampled. This can change depth support and the full-resolution recovery decision. Precise can also change which features are selected. At 5/8 scale the proposed shift is 0.4 original pixels. If recovery chooses full resolution, use 0.25 pixels on that pair. The solver, four-interval history and rejection rules remain unchanged. Gaps split a trajectory into independent chains. Only the launch chain has a known orientation.

## Reproduce privately

Use the [exposure experiment setup](../exposure_transfer/README.md#reproduce-locally), including its two native extensions, one-worker limits and five authorized archives. Complete its three camera captures first. Set `prior` to the folder containing those manifests and reader histories, `root` to the local archive directory and `run` to a fresh private directory outside the checkout.

```bash
set -e
prior="${prior:?set the earlier exposure capture directory}"
run="${run:?set a fresh private directory}"
root="${root:?set the local archive directory}"
python -m pytest -q experiments/stereo_odometry/centres
python -m stereo_odometry.centres.parity "$root" "$run/parity.json"
python -m stereo_odometry.centres.parity "$root" "$run/parity.json" --verify
folder="$run/streams"
s=stereo_odometry.centres.study
python -m "$s" capture "$root" "$prior" "$folder" dev
fit="$(python -m "$s" score "$root" "$prior" "$folder" dev)"
python -m "$s" score "$root" "$prior" "$folder" dev --verify
python -m "$s" capture "$root" "$prior" "$folder" eval --development "$fit"
python -m "$s" score "$root" "$prior" "$folder" eval --development "$fit"
python -m "$s" score "$root" "$prior" "$folder" eval --development "$fit" --verify
python -m stereo_odometry.centres.timing "$root" "$prior" "$folder" "$run/latency.json" --development "$fit"
python -m stereo_odometry.centres.tables "$root" "$prior" "$folder" experiments/stereo_odometry/centres/comparisons.csv --development "$fit" --verify
```

The development report digest binds the three fitted routes and the secondary multiplicative distance checks. The same number should appear after verified development scoring. Evaluation has no scale fit. Each capture resumes only from complete matching files. Add `--verify` to the capture command to independently replay all stereo images against those files. Score checks the full split before opening any survey. Exact trace verification requires the same native binaries and software environment as the original acquisition. Timings are new measurements. The timing run requires repeated camera outputs to agree exactly.

The final command verifies the [aggregate table](comparisons.csv). To export a fresh copy, supply a new output path and omit `--verify`. Each row compares one candidate with Stock on that condition. Columns giving terminal positions and RMS always refer to the paired launch prefix. If `prefix_intervals` is below `intervals`, both prefixes end at the first loss. The paired chord errors require both cameras to support the window. A missing bearing or bend is empty.

Keep all images, positions, sensor traces and individual estimates private. The previous observations and camera code remain unchanged.
