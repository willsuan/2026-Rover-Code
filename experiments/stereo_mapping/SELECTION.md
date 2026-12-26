# Frozen mapping comparison

The [protocol](PROTOCOL.md) preceded fitting. This note fixes the scoring choices before replay of sections 20 and 12.

## Selected predictor

A reciprocal three-way semi-global matcher searches 96 disparities in the last stereo pair. A 1 px left/right check, support-weighted local smoothing, capped past weight and a 1.5 px innovation gate form the image-space depth memory. Each transition uses at most 800 previous corners and metric PnP with bidirectional left-image tracks. Projected rays compete by nearest supported layer, mixing only samples within 1.5 px inverse depth of that layer. The renderer transports the fused previous geometry directly to the right view, avoiding an extra interpolation through the current left grid.

At each observed ray, a network sees projected grayscale, image location, subpixel phase, patch differences, confidence, local detail, the two previous intensities relative to the centre and their availability, plus six matching costs. The costs come from a ±1 px inverse-depth sweep projected at both times. Each cost aggregates clipped absolute residuals over a 5 × 5 patch of valid projected rays. The output is a convex appearance mixture, an additive correction bounded to ±12 gray levels, and an estimated absolute-error scale. Invalid historical taps default to the centre. This model never edits measured depth.

The fit sampled 757,760 rays from 370 intervals of section 21. Selection used 215,040 rays from 105 intervals of section 22. The demo and buffer were excluded. Each interval supplied 2,048 different sites. Epoch selection minimized sample-average absolute intensity error. The 16-, 24- and 32-unit variants scored 3.371, 3.295 and **3.254** gray levels. Use two layers of width 32 for both neural methods. The temporal model selected epoch 15 of 18. The patch control selected epoch 18 (5.563) and robust linear scored 3.866. These are development measurements on supported samples, not whole images.

The expected numeric bundle SHA-256 on the original CPU environment is `04f10d1d5d8e40959e35eef1e0c5e69b34c37e567647d285a58d72587e2399f8`. The released source trains the chosen width. It stores accepted sample identities and epoch histories with the model. Numerical differences can occur on other systems.

## Fixed outcomes

Run the complete two reserved sections, separately. In addition to carrying the previous right or copying the current left, compare the following.

| Name | Geometry | Appearance |
| --- | --- | --- |
| `single` | Last complete stereo pair | Current left, bilinear |
| `fused` | Recurrent | Current left, bilinear |
| `right_warp` | Recurrent | Project the previous right, use the current left where that lookup is unavailable |
| `linear` | Recurrent | Robust regression with all descriptors |
| `patch` | Recurrent | Learned local filter with the current patch and geometry features |
| `temporal` | Recurrent | Selected filter with both prior cameras and the cost volume |
| `single_filtered` | Last complete stereo pair | Same temporal filter, removing recurrent geometry at inference only |

All geometric methods hold the previous right pixel where they cannot transfer a current-left ray. Include tracking failures in whole-image error. Average per-frame errors equally. For each difference, draw 3,000 circular moving-block resamples of length 32 intervals. Intervals are descriptive within each recording.

Measure absolute-error ranking at 70% retention on common pixels of each eligible frame. Keep the temporal estimates fixed while changing the ranking variable. Report empirical coverage of a nominal central 90% Laplace interval with half-width `log(10) × scale`. The auxiliary disparity check compares both transported maps to the current measured left map projected into the right image, restricted to jointly valid sites with current projected weight ≥0.2 and disparity ≥2 px. This is a consistency check with the same matcher.

Use one OpenCV thread and limit BLAS and OpenMP to one. Measure the causal prediction and the separate stereo update, excluding data loading, comparisons and scoring. The summed time is a host diagnostic, not a deadline guarantee.
