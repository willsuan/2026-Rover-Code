# Close inspection on new procedural sites

The [same-support trial](PROTOCOL.md) recovered some fine detail but left **more than half of the close hits wrong**. The learned mixture passed the specified mean-error tests. Its advantage over the strongest simple methods was too small to recommend the extra complexity as a default. Retain the robust geometric estimate as a diagnostic and show both failure masks. Nothing here validates navigation, measured range on real terrain, or online mapping.

## Evidence

The four fitting sites contributed 180,224 sampled eligible pixels from 11 cameras. Two validation sites contributed 70,656 from five cameras. Validation selected epoch 10 for the global mixture and epoch 4 for the adaptive network. Their absolute disparity errors on the validation sample were 4.373 and 4.277 px, respectively. The numerical package on this host had SHA-256 `3643b33968fe8244864fc08cee554812cfa5019d51a8ce78b1da338450cd66e5`.

All five test maps completed. Fourteen of 15 inspection cameras were outside the rocks. Placement 1 at seed 4421 was skipped by the predeclared inside-rock check. There were 2,752,512 query pixels, 1,582,623 original hits, 97,142 of them on sky, and 982,970 eligible for refinement. Every method kept exactly these original hits.

Of 1,760,941 true close pixels, 1,039,246 had a hit and 834,473 were eligible for change. Pooled close coverage was 59.02%. Averaging coverage equally across sites gives 62.84% close and 61.97% over all finite surfaces. All errors below first pool supported pixels **within** each site and then average the five sites equally. These results include distant background visible through missing foreground. They exclude sky and pixels with no estimated surface.

## Close results

Close means within 2 m of the requested focal plane. Failure means disparity more than 1 px off **or** axial error over 10%. The last column uses a separate absolute 5 cm threshold.

| Estimate | Disparity MAE (px) | Axial MAE (cm) | Failure | Over 5 cm |
| --- | ---: | ---: | ---: | ---: |
| Original merged disks | 21.601 | 85.29 | 79.52% | 56.70% |
| Nearest raw disk | 22.754 | 86.68 | 83.80% | 60.01% |
| Lower median | 18.395 | 146.15 | 63.25% | 38.88% |
| Strongest single weight | 18.555 | 179.79 | 67.85% | 41.71% |
| Weighted median | 18.173 | 175.16 | 63.97% | 39.83% |
| Guarded weighted median | 18.197 | 81.82 | 58.08% | 34.55% |
| Strongest guarded weight | 18.251 | 82.06 | 63.40% | 36.49% |
| Front consensus | 18.503 | 105.53 | 57.56% | 34.15% |
| Quantile band | 19.252 | 113.98 | 58.63% | 35.79% |
| Robust guarded estimate | 18.189 | 81.79 | 57.54% | 34.34% |
| Local guarded median | 18.199 | 82.11 | 58.00% | 34.49% |
| Local front median | 18.439 | 105.23 | 57.44% | 33.94% |
| Fitted global mixture | 18.180 | 81.84 | 57.55% | 34.33% |
| Fitted adaptive mixture | 18.168 | 82.04 | 58.51% | 34.19% |

The adaptive mixture cut mean close disparity error by 15.9% against the original. Its advantage over weighted median was just 0.005 px. That control had much worse axial error because a distant background occasionally won. The robust guarded estimate gave fewer failures and lower axial MAE than the adaptive mixture. The analytic front rule failed its separate criterion because its mean disparity error exceeded the unweighted median's.

Over **all finite hits**, original, robust and adaptive estimates gave 19.525, 16.642 and 16.595 px disparity MAE. Corresponding failures were 66.74%, 48.85% and 49.91%. The weighted median reached 15.631 px but 159.03 cm axial error versus 82.37 cm adaptive. A small difference on a single mean is weak evidence when depth, disparity and outlier measures disagree.

## Per-site sensitivity

| Site | Close hits | Original px | Robust px | Adaptive px | Original failure | Robust failure | Adaptive failure |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| 4373 | 123,382 | 24.001 | 24.267 | 24.288 | 81.08% | 76.73% | 77.19% |
| 4391 | 184,426 | 7.142 | 4.421 | 4.465 | 79.04% | 35.75% | 41.53% |
| 4397 | 224,052 | 6.151 | 5.388 | 5.246 | 61.66% | 50.02% | 47.93% |
| 4409 | 233,828 | 10.424 | 8.002 | 7.866 | 89.68% | 61.48% | 60.97% |
| 4421 | 273,558 | 60.286 | 48.866 | 48.973 | 86.13% | 63.73% | 64.94% |

The adaptive version improved disparity on four sites versus the original and four versus the front rule. It beat the robust control on just two. At 4373 camera 0, only 5,975 of 32,180 close hits could change and the adaptive version still failed 97.1%. At 4421 camera 2, the nearest reference surface was only 0.469 m away. Original and adaptive disparity errors were 130.60 and 108.68 px. This query strongly affects the mean. As a sensitivity check, dropping all of 4421 gives 11.930 px original, 10.520 robust and 10.466 adaptive. The headline comparison keeps all usable sites.

## The original display case

Development view 35 had 24,439 close hits. The original produced 16,555 failures and 9,631 axial errors over 5 cm. The robust rule reduced these to 9,996 and 458. The adaptive estimate lowered disparity MAE from 5.938 to 2.445 px but **increased** failures to 18,989. It left 773 axial errors over 5 cm. The robust rule reached 1.360 px and 3.66 cm MAE. The earlier [query-specific rejection](../views/RESULTS.md) kept almost none of this rock at high confidence. Refinement and rejection answer different questions.

On the whole original image, including sky, view 35 had 42,570 wrong hits before refinement, 35,670 after the robust rule and 44,598 after adaptive refinement. View 43 improved from 38,939 to 29,832 and 29,922, respectively. On view 3 the wrong count rose slightly from 17,266 to 17,270 and 17,285. These examples describe the development display only.

## Serial cost

Times are process CPU and wall milliseconds for 14 queries on the same arm64 host with one worker. They include computing all geometric proposals and the adaptive mixture, excluding target rendering, evaluation, the global control and file output. The map is built once per site. Simulating and processing 64 source pairs took a median 20.39 CPU seconds, 21.16 wall seconds.

| Query stage | CPU median / p95 ms | Wall median / p95 ms |
| --- | ---: | ---: |
| Original projection | 47.49 / 62.51 | 48.51 / 65.04 |
| Per-frame candidates | 190.27 / 371.03 | 193.42 / 377.52 |
| Proposals and cues | 227.41 / 490.85 | 230.54 / 501.08 |
| Adaptive mixture | 22.05 / 48.34 | 22.39 / 48.77 |
| Combined | 494.98 / 945.24 | 502.13 / 963.40 |

These are offline diagnostics on shared simulated terrain, with correlated rays and only five independent sites. Keep the original measured map, masks, query and method labels together when presenting them.
