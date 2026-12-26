# Correcting stereo orientation with distant features

[Initial support test](SUPPORT.md) · [Motion protocol](PROTOCOL.md) · [Frozen choice](SELECTION.md) · [Results](RESULTS.md) · [Aggregate data](comparisons.csv)

A remote hill can be useful for measuring a turn even when its distance is highly uncertain. This experiment keeps the [adaptive stereo camera](../exposure_transfer/README.md) and its metric depth measurements intact. It adds an independent estimate of rotation from texture with small predicted parallax. A failed bearing measurement leaves the original motion unchanged. Failure of the camera itself breaks both histories. All recorded imagery comes from an external pushcart.

## Estimate a turn

The [streaming reader](stream.py) takes a camera timestamp in microseconds, a conditioned stereo pair and the camera motion from that exposure to the preceding exposure, or a missing motion. A [small state machine](observations.py) retains an anchor pair and multiplies successive camera steps. Measure a new turn when this net baseline reaches 1.5 m. Reset on a failed transition, a break in the clock, an excessive turn or a long wait. The [support screen](support.py) uses signed stereo correlation and forward and backward optical flow on both ends of the interval. Only the final exposure gets a rotation update. No translation changes and no earlier position is edited.

For anchor bearing `u` with unit final component and local signed disparity `d`, the predicted target ray is

```text
ray = Rᵀ (u − t d / (f B))
```

Here `R` and `t` map target camera coordinates to the anchor camera, `f` is the focal length in pixels and `B` is the baseline in metres. Warp the target disparity back to the anchor before combining it with the original measurement. Project the ray and subtract the prediction from the tracked position to get a two-component image residual. Linearize it with respect to a small right rotation, depth and translation. The four alternatives in the [solver](angles.py) differ in how they handle finite depth and uncertainty.

* **Rotation only** takes bearings at face value when predicted parallax is below 0.5 pixel.
* **Signed stereo** adds uncertainty along the two-dimensional displacement induced by disparity error and marginalizes an isotropic translation error independently at each point.
* **Epipolar** measures only image disagreement across the predicted direction of parallax. This is insensitive to disparity error at first order.
* **Joint** fits three angles, an affine disparity error field in normalized image coordinates and a translation error shared across tracks. These extra unknowns let the fit explain a coordinated pattern of image residuals without forcing it into the turn. Only the angles reach the output.

The fits use 0.18 pixel image noise, a disparity uncertainty of 0.13 pixels plus half the absolute disagreement between stereo measurements and a translation allowance of 12 mm plus 3 mm per metre. The rotation prior uses 0.055° per metre. Joint gives the disparity offset and slopes standard deviations of 0.15, 0.25 and 0.25 pixels. These are working weights. They have no probabilistic calibration guarantee.

Cap each 64 × 32 pixel region at four effective measurements. Solve five reweighted regularized linear systems with Cauchy scales 4, 3, 2.5, 2.5 and 2.5. Require the declared image spread both initially and among the final inliers. Insist on at least 60% inliers within three weighted residual units and a normalized posterior angle covariance trace at most 2.4. Reject corrections above 0.20° per metre. Clip the applied magnitude at 0.07° per metre. The half-strength ablations halve the result after clipping.

## Check the public measurements

Run `python experiments/stereo_odometry/distant/check.py` with standard Python to reconstruct the development choice and check the rounded evaluation thresholds. It independently recovers RMS error from [nonoverlapping travel blocks](profile.csv) and checks support counts. That arithmetic cannot verify the underlying measurements.

Plot `stock_rms_xy_m` and `joint_rms_xy_m` against `end_travel_m` for each view of a section. Both columns use horizontal errors over the same block, with factory calibration. The last block includes the remaining travel. The `applied` and `opportunities` columns count angle updates ending in that block. The file contains no imagery, coordinates, timestamps or per-step motions.

## Reproduce locally

Use the same one-worker environment and complete `dev`, `check` and `eval` outputs from [the exposure replay](../exposure_transfer/README.md#reproduce-locally). Set `root` to the authorized local Devon archives, `prior` to the exposure observations directory and `work` to an empty private output directory. Keep all original and altered images, ordered measurements, tracks, positions and motion histories private.

```bash
set -e
root="${root:?set local archive folder}"
prior="${prior:?set exposure observations directory}"
work="${work:?set private output directory}"
s=stereo_odometry.distant
python -m pytest -q experiments/stereo_odometry/distant
for spacing in 0.5 1.5 3.0
do
  python -m "$s.probe" "$root" "$prior" "$work/support-$spacing.json" --spacing "$spacing"
  python -m "$s.probe" "$root" "$prior" "$work/support-$spacing.json" --spacing "$spacing" --verify
done
python -m "$s.observations" "$root" "$prior" "$work" dev
python -m "$s.observations" "$root" "$prior" "$work" dev --verify
python -m "$s.study" capture "$root" "$prior" "$work" dev
python -m "$s.study" score "$root" "$prior" "$work" dev
python -m "$s.study" score "$root" "$prior" "$work" dev --verify
key="$(python -c 'import hashlib,sys; print(hashlib.sha256(open(sys.argv[1],"rb").read()).hexdigest())' "$work/choice.json")"
python -m "$s.observations" "$root" "$prior" "$work" eval --selection "$key"
python -m "$s.study" capture "$root" "$prior" "$work" eval --selection "$key"
python -m "$s.study" score "$root" "$prior" "$work" eval --selection "$key"
python -m "$s.observations" "$root" "$prior" "$work" eval --selection "$key" --verify
python -m "$s.tables" "$root" "$prior" "$work" experiments/stereo_odometry/distant/comparisons.csv --selection "$key" --verify
python -m "$s.profile" "$root" "$prior" "$work" experiments/stereo_odometry/distant/profile.csv --selection "$key" --verify
python experiments/stereo_odometry/distant/check.py
for split in dev eval
do
  python -m "$s.bench" "$root" "$prior" "$work" "$work/$split-latency.json" "$split" --selection "$key"
done
```

Each correspondence manifest binds the previous ordered camera steps, image fingerprints, exposure treatments and software identity. Camera capture processes the full chronology. The score command regenerates forecasts, verifies each ordered digest and only then reads the surveyed positions. The table verifies both score reports before export. To save a separate table, use a fresh destination for `tables` and omit `--verify`. The recorded software and numerical environment must match for an exact repeat.

The CSV separates factory and common scaled diagnostics. The `prefix` field counts uninterrupted steps from launch. Empty direction cells indicate unavailable windows. All angles use degrees. A column such as `angle95_50_deg` gives the p95 absolute difference between the estimated and measured unsigned angles formed by two 10 m legs starting at least 50 m apart. This is insensitive to the globally unknown orientation of a segment. The absolute bearings use only the connected launch prefix. All overlapping windows share much of the same evidence.
