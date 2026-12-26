# Rotation updates from distant stereo tracks

[Support probe](SUPPORT.md) · [Frozen camera](../exposure_transfer/README.md) · [Decision criteria](../centres/PROTOCOL.md)

## Evidence for trying the idea

The independent signed stereo probe on original development images found the following support. We used neither survey positions nor attitude measurements to sample intervals. Each interval runs until the **estimated net displacement** first reaches the listed spacing. The support screen requires ten reciprocal tracks across at least three horizontal bins and a span of 160 pixels horizontally and 18 vertically.

| Section | Useful / sampled at 0.5 m | At 1.5 m | At 3 m | Median tracks at 1.5 m | Median below 2 px |
|---|---:|---:|---:|---:|---:|
| 22 | 50 / 64 | 44 / 64 | 16 / 37 | 37.5 | 8.5 |
| 08 | 64 / 64 | 58 / 64 | 41 / 64 | 30.5 | 18 |
| 21 | 64 / 64 | 64 / 64 | 51 / 51 | 97 | 75 |

The 1.5 m option covers 166 of 192 sampled intervals. It has a longer rotation baseline than 0.5 m and better availability than 3 m. Keep 1.5 m as the primary spacing. The **below 2 px** column is diagnostic only. The [stereo depth algorithm](../trails/patch.cpp) remains unchanged and contributes no validity mask, selected coordinates or depth threshold to the angular matcher.

## Motion hypothesis and controls

Apparent angular displacement on distant texture may constrain heading drift better than repeatedly estimating orientation with nearby points. Test only a **camera-frame rotation** at the final exposure of each disjoint interval. The previous orientations, every translation, failed transitions and full-resolution retries remain unchanged. Start the next interval at that exposure. Restart on a camera gap, rejected increment, a turn above 0.25 radian or a span over 40 intervals. Do not extrapolate a rejected angle update or connect through a lost observation. Verify every original motion, timestamp, input digest and exposure conditioning decision against the earlier experiment.

Use the existing adaptive camera on sections 22, 08 and 21 for development. Use all four image conditions on 22 and the original images on 08 and 21. Compare the unchanged camera and the following correction families, each with half and full update strength.

* **Rotation only** ignores depth once predicted parallax is below 0.5 pixel.
* **Signed stereo** compensates translation with a signed disparity estimate from the two stereo pairs. A negative value is a local correlation measurement with uncertainty. It never becomes a point with negative depth.
* **Epipolar** estimates the rotation from residuals perpendicular to the direction of parallax. It avoids trusting a particular disparity in that direction.
* **Joint** estimates a rotation with additional nuisance parameters for a shared disparity error across the image and uncertain translation. Discard the nuisance estimates and apply only the incremental rotation.

Each method must count weak or inconsistent support as a refused angular update. Retain the old visual motion on those transitions. Use a bounded robust fit, check conditioning and report failures. If an alternative is motivated by a failed development result, record it explicitly and keep the original controls. Commit all models, diagnostics and the choice before any new angular forecasts on sections 12 and 20.

## Selection and retrospective test

Choose by rotation-invariant shape, which is measurable on segments disconnected from launch. Compare unsigned angles between 10 m legs whose starts are separated by at least 10, 25, 50 or 100 m of surveyed travel on an uninterrupted segment. Use the [same targets](../path_fit/geometry.py) for all methods. For each separation average median and p95 absolute angle errors, dividing by 0.24° plus 0.009° per metre of separation. Average equally over separations, conditions within each section and finally sections. Select the lowest cost updated model. Require at least 5% improvement over the unmodified camera and lower per-section loss on at least two sections. Preserve a failed choice as a diagnostic.

Use only camera pixels, the fixed camera geometry and the current and earlier frozen camera estimates during replay. No true starting attitude, survey, direction sensor, section label, unmodified twins, disturbance flags or future samples in the estimate. Keep all [Devon Island pushcart](https://asrl.utias.utoronto.ca/datasets/devon-island-rover-navigation/rover-traverse.html) imagery, tracks, motion and individual observations private.

Both evaluation sections have appeared in earlier studies. The primary test compares the selected model versus the unchanged camera under **factory calibration** with the [earlier geometry criteria](../centres/metrics.py). On each route require 15% lower horizontal RMS and p95 absolute 10 m bearing error on the recorded stream and on the arithmetic mean of the three disturbed views. Allow no more than 5% regression in either metric or the horizontal endpoint on any individual view. Keep every previously accepted interval, no new accepted step-length errors above 1 m, at most 2 mm increase in median or p95 10 m chord error, at most 10 mm increase in 25 m p95 and no more than two percentage points lost in 10 m success. Also report full spatial endpoints and single-worker timing. A separate comparison with the same frozen distance multiplier on both sides cannot change this decision. Cases share the underlying physical recording. Overlapping windows are descriptive.
