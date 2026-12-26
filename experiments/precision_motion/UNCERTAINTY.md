# Can the observer tell when its position is unreliable?

[Position criteria](PROTOCOL.md) · [Test splits](DATA.md) · [Pose filters](FIT.md)

A visible uncertainty estimate is useful only if it is honest about missing evidence. Keep the position filter, its selection and every position comparison unchanged. The following additional experiment produces a radius for passive review at each of the 50 updates. It cannot suppress a drive, change a route or command the rover.

## Design before scoring

* Fit one small causal recurrent quantile model to log horizontal distance error on the training sequences after freezing the pose reader. Inputs come from the current and previous sensor blocks, visual constraints, geometry checks and the reader's own changes. Use a 32-unit GRU, a bounded log scale, quantile 0.9, AdamW and gradient clipping. Select the epoch on development pinball loss. Compare with a fixed radius and a radius depending on elapsed step alone. All shapes are learned without calibration or test labels.
* Fit one additional, independent scalar per method on the calibration split. For each physical drive, take the **maximum** ratio of horizontal error to predicted scale over 50 timestamps and all its appearances within a group. In each of the six development-style groups take the ordered score at rank `ceil(0.95 × (n + 1))`, using the largest score for a tiny pilot if needed. Use the largest of the six factors. Repeated appearances never count as extra independent motions.
* Compare simultaneous coverage across time and views on the three test groups, the gap, and each mount and blind stress. Report radius distributions, endpoint misses while the radius is at most 80 mm, and time spent in that narrow state. For a useful result require empirical simultaneous coverage of at least 95% in **each** of the three main groups and low-progress gap, and smaller mean radius than both controls in all three main groups. Retain every stress result even when it fails. Compare the independent array and streaming implementations.
* This is a test of calibration across sampled conditions. A ranked, split calibration cannot guarantee performance on new optics, distributions, longer drives, real terrain or the robot. A blind or stale camera still needs an independent warning. Do not interpret a small estimated radius as authority to move.

## Replays and latency

For timing, sample uniformly by within-stratum index across each block and view, including physical motion partners. In each pass use eight low-progress and eight uniform per block on each full view, the first four sampled motions in each stratum on the half-size views, and sixteen ordinary per block. This gives 384 replays. The pilot uses every replay. Swap first method on successive replays and reverse that order on the second pass. Use the same in-memory input for each pair with only the scheduled images passed to each method. Warm up both methods first. Include stream initialization and all observer operations. Exclude model file loading, synthetic rendering and the separate radius experiment. Compare every position with the saved predictions.

## Saturation stress

For the additional glare test use both eyes, identical pixel coordinates and the same illumination schedule. Normalize pixel centers by width and height. For time `t` in seconds let the center be `(0.14 + 0.72 t / 5, 0.68 + 0.13 sin(2π t / 2.5))` and let `q` be squared elliptical distance with radii 0.23 and 0.25. Use `w = sin²(π t / 5)`. Apply `round((1 − 0.42 w) I + w (72 + 295 exp(−q / 2)))`, clipping to byte range. Preserve missing observations, trace, optics and the underlying unmodified images. Include an unchanged replay check, the perturbed and original byte identities and clipped-pixel counts.
