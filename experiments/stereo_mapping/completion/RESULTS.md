# What changed where the right camera had no projection

On the 11 reserved blocks of Devon Island section 08, the adaptive appearance filter reduced whole-image mean absolute error **from 5.131 to 3.707** (27.8%). Compared with the best additional control, a global learned mixture at 4.099, error fell 9.6%. The filter changed only pixels without a usable projection. It added **zero measured depth**.

This is a hand-pushed stereo cart and an isolated withheld right exposure. The section was already used for other development in this repository. The [protocol](PROTOCOL.md) excludes all twelve prior transfer clips and a further 16 frames to either side. The comparison asks whether a frozen second filter helps on other stretches of this same recording. It cannot quantify CU rover performance, transfer to a new camera or generalization to other field sites.

## What was frozen

The model in the [earlier replay](../RESULTS.md) remains unchanged. The [new fit](README.md) used 757,760 unsupported sites from 370 section 21 intervals. The global and per-pixel mixtures selected epochs 1 and 17 on 215,040 sites from 105 section 22 intervals. Their selection errors were 9.748 and 5.112. The fitted completion package has SHA-256 `fcece2bd0d6ffe5dd9faa4622cad599be1a075f00874cd0b8722c60db10a34d0` on the original host.

Section 08 supplied 1,175 frames. Resetting at 11 block starts and three capture gaps left 1,161 eligible transitions. Five weak left-track checks and one failed consensus led to six refusals. The whole-frame score includes all six with the same carry fallback. Projection coverage averaged 84.42% including these refusals. On accepted intervals, 192,706,067 pixels remained exactly as predicted by the original filter and 34,376,173 received a new estimate.

## Which fallback worked

All cells are absolute grayscale errors before display rounding, on a 0–255 scale. Each frame gets equal weight. Whole-image scores use identical predictions on supported pixels. The remaining columns use accepted frames and average over their respective nonempty regions. Border pixels have a projected disparity that would sample outside the current left image. Holes have no projected disparity. On average 25.66% of unsupported sites were border pixels.

| Section 08 fallback | Whole image | Missing region | Border | Holes |
| --- | ---: | ---: | ---: | ---: |
| Carry the old right pixel | 5.131 | 12.957 | 17.835 | 10.941 |
| Rotation warp | 4.406 | 8.548 | 17.166 | 4.874 |
| Warp the previous right with nearby disparity | 4.133 | 6.915 | 10.205 | 5.094 |
| Prefer the current left sample | 4.333 | 8.358 | 10.205 | 6.764 |
| Global mixture | 4.099 | 6.644 | 12.349 | 4.158 |
| **Adaptive mixture** | **3.707** | **4.097** | **6.043** | **3.115** |

The largest gain over the global control came at the border, where selecting between previous-camera hypotheses matters. Against carrying, the mean error over the missing region fell 68.4%. A brightness estimate can look convincing even when its underlying disparity hypothesis is wrong.

## Block outcomes and counterexamples

The adaptive mixture beat every control in a majority of the blocks. A win is a strictly lower whole-image error. All six refused transitions tie. Adjacent images are strongly dependent.

| Opponent | Blocks won by adaptive | Frame wins | Losses | Largest loss |
| --- | ---: | ---: | ---: | ---: |
| Carry | 10 / 11 | 960 | 195 | 0.0345 |
| Rotation | 10 / 11 | 959 | 196 | 0.0345 |
| Previous right | 10 / 11 | 913 | 242 | 0.3827 |
| Current left | 11 / 11 | 1,150 | 5 | 0.1663 |
| Global mixture | 11 / 11 | 1,155 | 0 | 0 |

* On the first block, the old right pixel was already very accurate. Carrying scored 1.097 and the adaptive mixture scored 1.120 on the entire image. Across all 195 losses to carry, the old right pixel differed from the answer by only 0.870 on average in missing regions.
* At frame 21292, the previous-right warp alone beat the selected model 3.959 to 4.342. Border error grew from 6.86 to 12.32. Adapting weights can discard a good temporal match.
* At frame 20773 a weak-track refusal forced every arm back to the previous right image. Whole-frame error was 30.77. Completion cannot repair lost motion in this experiment.
* Ranking by the lowest predicted brightness-error scale and retaining 70% of the missing sites in each accepted frame yielded 2.482 MAE. Nominal central 90% Laplace intervals covered 90.83% with a mean half-width of 9.71 gray levels. These figures concern missing-region intensity alone.

## Rechecks on previously examined recordings

After section 08 finished, the frozen filter ran on the two earlier comparison sections. These are retrospective checks. It reproduced the previous frame schedule, refusals, inlier counts and coverage. Each base score agreed within the [native replay tolerance](../cpu/README.md#frozen-parity-and-timing-checks). All six fallbacks shared that same base on every frame.

| Fallback | Section 20 whole | Section 12 whole | Section 20 missing | Section 12 missing |
| --- | ---: | ---: | ---: | ---: |
| Carry | 4.795 | 5.507 | 18.820 | 15.709 |
| Rotation | 3.932 | 3.885 | 12.552 | 7.464 |
| Previous right | 3.491 | 3.866 | 8.781 | 7.174 |
| Current left | 3.490 | 4.250 | 8.918 | 9.111 |
| Global mixture | 3.400 | 3.656 | 8.511 | 6.208 |
| **Adaptive mixture** | **2.919** | **3.224** | **4.653** | **3.939** |

* On section 20, whole-image error fell 39.1% versus carrying. The adaptive mixture lost 168 of 1,442 intervals to carry and three to the global mixture. The worst loss to carrying was 0.049 at 48062. At 47656, preferring the current left sample instead improved the whole-image score by 1.829.
* On section 12, error fell 41.4% versus carrying. All 2,760 accepted intervals improved versus carry and the same five refusals tied. The adaptive filter lost 26 times to the global mixture. At 30358, hole error rose from 10.01 to 17.11 despite lower border error.
* Nominal 90% interval coverage over missing regions was 92.08% and 93.12%. Mean half-widths were 10.59 and 9.44 gray levels. The lowest-scale 70% of those pixels had mean errors 2.630 and 2.164.

## Additional serial cost

Measurements used the same arm64 Mac, serial library settings and Accelerate base as the [paired prediction benchmark](../cpu/README.md). This initial comparison uses the NumPy completion filter. Values are median / 95th percentile in milliseconds on accepted frames. The host also ran other work. The combined column adds base prediction, completion and a fresh measured stereo update. Controls, scoring, model loading and archive reads are excluded. Stage percentiles need not sum.

| Section | Clock | Base prediction | Color candidates | Adaptive mixture and write | Added total | Combined |
| --- | --- | ---: | ---: | ---: | ---: | ---: |
| 08 | Process CPU | 64.56 / 82.09 | 8.69 / 16.45 | 12.40 / 19.63 | 21.40 / 32.99 | 144.06 / 168.39 |
| 08 | Wall | 79.85 / 129.30 | 10.37 / 27.51 | 14.98 / 33.59 | 25.71 / 55.90 | 177.45 / 271.31 |
| 20 | Process CPU | 57.72 / 71.55 | 7.48 / 14.52 | 10.93 / 17.71 | 18.84 / 29.95 | 133.47 / 153.00 |
| 20 | Wall | 65.96 / 97.70 | 8.41 / 21.29 | 12.38 / 28.37 | 21.09 / 44.11 | 152.90 / 229.19 |
| 12 | Process CPU | 61.61 / 75.27 | 11.24 / 19.31 | 16.97 / 23.48 | 28.50 / 39.51 | 149.01 / 169.30 |
| 12 | Wall | 83.84 / 122.32 | 15.12 / 30.31 | 22.19 / 37.91 | 38.25 / 62.60 | 204.82 / 278.13 |

## Integration decision

The adaptive mixture passed the [four predeclared checks](PROTOCOL.md#criteria). Use it as an optional offline display layer. Keep the original support and an explicit mark on every estimated pixel. Keep the carry fallback for refused tracking. The [loss probe](README.md#inspect-losses-without-reading-any-imagery) exposes where a simpler rule was better.

A subtle counterexample is section 08 frame 20540. Despite 711 inliers and 85% projection coverage, carrying already had a missing-region MAE of 0.755. The learned filter raised it to 0.985. A stationary-scene gate might help, but its decision would have to rely only on information available before seeing the withheld frame. Reusing these frames to tune that gate would require a separate evaluation.

Keep this output out of measured stereo, occupancy, odometry and route selection. The method requires previous stereo measurements and cannot justify chaining generated right exposures into later observations. The [separate outage trial](../OUTAGE.md) addresses multi-frame loss.

The separate [native parity trial](native/README.md#paired-measurement) preserved all image and scale values on 08 while cutting median CPU time for the complete added work by 17.6%.
