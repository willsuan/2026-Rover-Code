# What changed when camera tiles shared a brightness error?

[Original selection](SELECTION.md) · [Registered follow-up](COHERENCE.md) · [Frozen record](../locks/joint.json)

**Keep the deterministic mean for point prediction.** On the 1,024 development starts, the combined distribution better described brightness variation than the selected flow. The evidence for improving the whole clip score is inconclusive. The original choice and the combined follow-up both go to the original eight reserved panels. Do not use the latter to change the former.

Camera, noise, target and grouping are unchanged. Each of the 1,024 starts contributes seven different commands, each with four RGB frames of 24 × 15 pixels. Eight noise draws are shared across sibling commands. The 18 existing scores of the learned mean, Gaussian and eight-step flow reproduced the original scores exactly at every start. The pooled control assigns identical forecasts to siblings, and therefore gets one seventh credit on retrieval.

| Development forecast | Energy ↓ | Brightness CRPS ↓ | Inside | Span | Retrieval | RGB RMS ↓ |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| Mean | 14.60189 | 1.21150 | — | — | 83.80% | 14.602 |
| Original Gaussian | 10.34286 | 0.90273 | 60.87% | 2.698 | 83.34% | 15.491 |
| Flow, eight steps | 10.33288 | 0.90331 | 60.64% | 2.703 | 82.92% | 15.456 |
| Covariance alone | 10.34254 | 0.87055 | 77.24% | 4.312 | 83.43% | 15.491 |
| Changing scales alone | 10.33159 | 0.89899 | 60.21% | 2.656 | 83.12% | 15.486 |
| Both | 10.33123 | 0.86152 | 75.50% | 4.036 | 83.02% | 15.486 |
| Both, pooled requests | 10.68341 | 0.88941 | 73.70% | 3.909 | 14.29% | 15.920 |

Energy scores the joint distribution of an entire predicted clip. RGB RMS uses the average image. Brightness is one scalar per frame, averaged over pixels and channels. CRPS is its continuous ranked probability score, with the correction over distinct pairs of draws. Inside and span measure how often the eight draws bracketed a frame's brightness, and the mean distance between the brightest and darkest draw. For exchangeable continuous draws with the observation from the same distribution, the expected inside rate is 7/9. A match to that number alone would not establish conditional calibration.

## How much came from each component?

Paired gains for both components together over the named control. Positive differences favor both. Parentheses give 95% intervals from 4,000 resamples of whole starts.

| Control | Energy gain | Brightness score gain |
|---|---:|---:|
| Original Gaussian | 0.01163 (0.00913, 0.01406) | 0.04120 (0.03489, 0.04752) |
| Eight-step flow | 0.00165 (−0.00194, 0.00517) | 0.04179 (0.03514, 0.04840) |
| Scales alone | 0.00036 (−0.00150, 0.00228) | 0.03747 (0.03162, 0.04314) |
| Covariance alone | 0.01131 (0.00977, 0.01286) | 0.00903 (0.00669, 0.01128) |

Covariance explained the increase in the observed brightness range. Most of the whole-clip improvement over the Gaussian came from the scales. The shifted-command energy was higher on all 1,024 starts, by 1.2663 on average. Changing commands matters to the forecast. This is no test of steering ability, cross-camera generalization or whether a generated obstacle is physically present.

## Run record

The additional scale network had 3,584 parameters. CU Alpine ran the 6,144-start fit twice on one CPU. Development loss fell from 0.47172 at epoch one to 0.46584 at the selected epoch 16. The first fit took 42.4 s preparing inputs and 20.5 s optimizing. Including setup, replay and archive writing, the allocation ran for 143 s. The corresponding development scoring job ran for 188 s with two identical passes. First-pass preparation, inference over all variants and metric calculation took 9.6, 42.7 and 29.6 s. These costs exclude the earlier camera and dynamics fits.

- Fitted record `4d4b6ae79bc7b3025d522492ccf4ab602c46011a3d044be639f8c030e2b8d116`
- Development summary `a3a3807ed6150944b9154508c8a0285b08ef7d730fbad3c7361e5745d2d447bb`
- Decision `d3eff2d0933da8a5352a90282e0231b7238c122cde4651782e1541e2040ce0ae`

Use [the CPU runtime](../cluster/README.md) and [joint.sh](../cluster/joint.sh). The smaller pilot accepts only development data and cannot unlock a reserved panel. The reserved path checks the original cameras, both navigation choices and the new decision before loading held observations.
