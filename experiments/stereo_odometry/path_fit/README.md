# Learning distance and turn corrections from the shape of a route

[Protocol](PROTOCOL.md) · [Selection](SELECTION.md) · [Results](RESULTS.md) · [Per-condition measurements](comparisons.csv)

A camera can make the right estimate of distance and still point its path the wrong way. This experiment separates those errors on a recorded stereo pushcart. The [earlier exposure reader](../exposure_transfer/README.md) supplies every accepted motion and track count. We leave that software unchanged. We fit only to development recordings from the same rig. An estimate here cannot establish CU rover performance.

## What the model sees

Each accepted camera increment contains a rotation `R`, translation `t` in metres, counts of matches and stereo inliers, and counts of landmarks and longer tracks. [The online correction](model.py) receives just this increment and those four counts. It returns a corrected increment without storing any trajectory, starting orientation or route identifier. Rejected intervals stay rejected. The translation always uses the previous orientation. The turn affects later translations.

Let `r` be the rotation vector of `R` in radians and `s` the length of `t` in metres. The six conditioning features are one, `s / 0.2 − 1`, `log2((inliers + 1) / 100)`, twice the inlier fraction minus one, twice the long-track fraction minus one and `|r| / 0.04 − 1`. Clamp each to the range from −1 to 1. Divide by at least one when computing fractions.

| Name | Adjusted quantity | Fitted coefficients beyond the shared scale |
|---|---|---:|
| Factory | None | 0 |
| Scalar | One distance multiplier based on measured 10 m chords | 0 |
| Drift | Camera-frame turn proportional to distance | 3 |
| Twist | Camera-frame turn linear in the three translation and three rotation components | 18 |
| Response | Additional distance multiplier from the six features | 6 |
| Joint | Response plus a turn correction from distance times the features and the three rotation components | 33 |

Each learned turn is a left rotation on the measured increment. The design uses 0.0002 radians per metre for the translational features and 0.001 radians per radian for the rotation features. A hyperbolic tangent bounds each change in angle by `0.0005 s + 0.0025 |r|` radians per axis. The additional distance multiplier uses 0.002 times the feature vector with the same type of saturation at ±0.01 from the base scalar. These bounds limit extrapolation. A wrong correction can still accumulate coherently.

## Training without inventing a starting heading

Every trajectory segment starts from its own identity transform. For distance supervision compare 10 m and 25 m chords. For direction supervision compare the unsigned 3D angles between pairs of 10 m legs starting at least 10, 25, 50 or 100 m apart along the survey. A single global rotation leaves those angles unchanged. There is no need to align a broken camera trajectory with the reference track. Unsigned angles can miss a reversal of curvature. We check absolute 10 m bearings from a measured launch orientation in the final evaluation.

[The differentiable integrator](geometry.py) carries a position derivative and the tangent of the accumulated rotation. Each step contributes a local turn derivative rotated into its segment. A perturbation of the preceding rotation adds the cross product of its tangent with the new displacement. Add the direct scale derivative. Both derivative sums restart along with position at a break. Unit tests compare each Joint coefficient with central differences.

[The fitter](fit.py) uses the robust loss and section weights in the protocol. It adds half the ridge strength times squared coefficient norm. Starting at zero, solve up to twelve reweighted Gauss–Newton systems and accept a decreasing step after at most seven halvings. Record early termination, the loss history and the held-section loss. Each cross-validation fold refits the base scalar using only its two training sections. The final models use all three development sections.

## Reproduce

Use the [earlier stereo setup](../exposure_transfer/README.md#reproduce-locally) and its complete `dev`, `check` and `eval` camera captures. The original method identities and paired clocks must verify. Run from the repository root with the same one-worker limits. Set `root` to the local authorized traverse archives, `prior` to the previous camera capture folder and `work` to an empty private output directory.

```bash
set -e
root="${root:?set the local archive folder}"
prior="${prior:?set the earlier exposure observations directory}"
work="${work:?set a private output folder}"
python -m pytest -q experiments/stereo_odometry/path_fit
s=stereo_odometry.path_fit.study
fit="$(python -m "$s" fit "$root" "$prior" "$work")"
python -m "$s" fit "$root" "$prior" "$work" --verify
for split in dev eval
do
  python -m "$s" capture "$root" "$prior" "$work" --split "$split" --fit "$fit"
  python -m "$s" score "$root" "$prior" "$work" --split "$split" --fit "$fit"
  python -m "$s" score "$root" "$prior" "$work" --split "$split" --fit "$fit" --verify
done
python -m stereo_odometry.path_fit.bench "$root" "$prior" "$work" "$work/latency.json" --fit "$fit"
python -m stereo_odometry.path_fit.tables "$root" "$prior" "$work" experiments/stereo_odometry/path_fit/comparisons.csv --fit "$fit" --verify
```

Each camera manifest stores the digest of every ordered forecast. Scoring regenerates all increments, verifies those digests and only then opens the position references. Repeating the fit and score verifies exact summaries for the same numerical environment. To export another table give a new path in the last command and omit `--verify`. Latency covers per-row validation, correction and copying after the visual estimate, excluding image processing and file operations. Both trial orders must match the sealed predictions.

The CSV reports each route and view separately. `prefix` and `travel_m` cover only uninterrupted launch travel. A zero-length prefix is not evidence for a low endpoint error. Empty cells indicate absent direction windows. `angle95_50_deg`, for example, summarizes the absolute error of angles between two 10 m legs whose starts are separated by at least 50 m. The windows overlap. The historical survey, individual camera observations and fitted artifacts stay private.
