# Visual augmentation helped a simulated missing camera and regressed on a cart

World-space appearance changes passed the [registered comparison](PROTOCOL.md) **for image prediction in this simulator**. They reduced whole-frame error under disturbances on every held terrain. The benefit was largest under moving shadows. The geometry model missed the clean-data requirement, and the separate recorded camera check favored repeating clean synthetic data.

## Evidence and budgets

The [reproduction commands](README.md) produced numerical bundle SHA-256 `34b32171e9e8f60b3f40fd4127570a36ac199e324e0963cbee647f0a6d273c6b`. Each fit used the same 368,640 projected ray identities from 180 intervals across four terrain seeds. Every eligible training and validation interval supplied 2,048 rays. There were no training or selection refusals. Each fitting set contained 737,280 rows after adding the repeat or intervention. The selection pool contained 552,960 rows across the same three streams on two other sites.

The repeat, global and spatial image fits chose epochs 7, 17 and 18. The corresponding geometry fits chose epochs 17, 18 and 18. The global and spatial models see the same sensor corruption in their sensor examples. Spatial structure differs in the lighting and dust examples.

The test grid comprised six new sites, three 16-frame clips per site and five environments. Every clip begins with a complete stereo pair. This yields **1,350 missing-right trials**, with 270 per condition. All three arms share the pose estimator and measured history on each trial. A left blackout caused refusal on that instant and on the next one, 36 refusals each for the sensor and compound conditions. The estimator recovered on the following interval in every clip. There were no other refusals. All 72 failures remain in the whole-frame and coverage scores.

## Image prediction

The primary comparison averages lighting, haze, sensor and compound equally within each terrain, then weights all six terrains equally. Mean absolute error uses the 0–255 intensity scale. The estimate holds the previous right pixel outside support, including refused frames. The bilinear baseline samples the current left at the same projected disparity as the filters. Lower errors are better.

| Environment | Canvas support | Carry | Bilinear | Repeat | Global | Spatial |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| Clean | 93.47% | 13.347 | 4.459 | 2.609 | **2.603** | 2.611 |
| Lighting | 93.39% | 14.027 | 3.935 | 3.123 | 3.503 | **2.609** |
| Haze | 87.01% | 7.657 | 4.576 | 1.883 | **1.875** | 1.889 |
| Sensor | 64.26% | 11.215 | 9.525 | 6.371 | **6.021** | 6.104 |
| Compound | 50.85% | 8.053 | 8.171 | 5.850 | 5.713 | **5.644** |
| Perturbed mean | | | | 4.307 | 4.278 | **4.062** |

Spatial augmentation lowered perturbed MAE by **5.69% against repeat and 5.06% against global**, beating both on all six test sites. Clean MAE rose by 0.079% against repeat, inside the 2% limit. Global augmentation scored better in three individual conditions. This is an effect of the chosen mix of disturbances.

The confidence interval below uses the image model's estimated absolute-error scale and a nominal central 90% Laplace interval. All three measures here condition on actual support. A bright, uniformly dusty frame can have low intensity error even when depth is unreliable.

| Spatial model | Supported MAE | Interval coverage | Mean half-width |
| --- | ---: | ---: | ---: |
| Clean | 1.973 | 94.91% | 4.89 |
| Lighting | 1.958 | 95.28% | 4.93 |
| Haze | 1.468 | 96.83% | 4.05 |
| Sensor | 3.918 | 83.54% | 7.12 |
| Compound | 4.309 | 83.32% | 7.64 |

## Geometric confidence missed the clean-data requirement

The Brier score measures the squared difference between the predicted probability of a good projected ray and its binary outcome. A good hit has a finite renderer surface, at most 1 pixel of disparity error and at most 10% relative axial error. Compare the same uncorrected depth on exactly the same supported rays. Lower is better.

| Environment | Repeat | Global | Spatial |
| --- | ---: | ---: | ---: |
| Clean | **0.012608** | 0.012917 | 0.013008 |
| Lighting | 0.017208 | 0.016199 | **0.014678** |
| Haze | 0.117035 | 0.062797 | **0.047517** |
| Sensor | 0.114100 | **0.063120** | 0.064285 |
| Compound | 0.257641 | 0.189999 | **0.187723** |
| Perturbed mean | 0.126496 | 0.083029 | **0.078551** |

Spatial training improved perturbed Brier by 37.9% against repeat and 5.39% against global. It beat both controls on every site's perturbed mean. But clean Brier increased **3.17%** against repeat, outside the predeclared 2% tolerance. The result therefore fails the adoption test for geometry.

| Spatial model | Failure on all supported | Failure at 70% retention | Canvas accepted at 0.95 | Failure among accepted | Uncorrected → corrected disparity MAE (px) |
| --- | ---: | ---: | ---: | ---: | ---: |
| Clean | 21.55% | 0.49% | 69.62% | 0.54% | 0.147 → 0.120 |
| Lighting | 21.65% | 0.64% | 68.84% | 0.67% | 0.162 → 0.143 |
| Haze | 17.49% | 1.54% | 62.71% | 1.34% | 0.230 → 0.211 |
| Sensor | 25.15% | 5.75% | 38.62% | 3.19% | 2.978 → 2.947 |
| Compound | 46.05% | 29.87% | 20.67% | **16.07%** | 8.874 → 8.815 |

The subpixel residual compares supported rays with a finite renderer surface. It cannot repair gross disparity errors. Under combined corruption, the global model accepted 18.46% of the canvas with 15.23% wrong and the repeat model accepted 19.03% with 24.59% wrong. A score of 0.95 was unreliable across all three. The [fresh-site recalibration study](confidence/README.md) investigates this failure separately.

## Exploratory transfer to a recorded stereo cart

Apply the same coefficients with no tuning to 12 windows in Devon Island section 08. This section is part of the repository's development data. These synthetic-only fits never saw its target images. The 180 intervals had no gap above three seconds. One weak-track refusal remained in the score. Mean canvas support was 83.56%. This was a hand-pushed cart, with no independent per-ray depth reference.

| Method | Whole-frame error | Supported error | Nominal 90% interval coverage |
| --- | ---: | ---: | ---: |
| Carry | 16.168 | | |
| Bilinear | 10.381 | | |
| Repeat | **5.904** | **4.722** | 82.43% |
| Global | 6.041 | 4.887 | 84.26% |
| Spatial | 5.989 | 4.828 | 83.26% |

Spatial augmentation increased error by **1.43%** against repeat. It won 87 intervals and lost 92, with one tie. It won half of the 12 windows. Neither the simulated improvement nor the exploratory transfer establishes a benefit on CU cameras.

## Compute

The loaded arm64 Mac used one OpenCV thread with the numerical libraries limited to one. Generating and extracting the six training and selection sites consumed 214.3 s of process CPU and 339.5 s wall. Training each pair of learned heads consumed 19.1–20.6 s of CPU and 20.7–25.1 s wall. Rendering the six held sites and their variants used another 97.1 s of CPU.

For the 1,278 accepted synthetic predictions, median process CPU times were 73.3 ms for shared motion and feature extraction, 42.2 ms for the spatial image head, 24.5 ms for its geometry head and 57.5 ms for a measured stereo update. Summing those stages on each trial gave median / 95th percentile times of 198.4 / 233.1 ms CPU and 211.1 / 274.6 ms wall. The cameras, labels, other controls and evaluation were outside these stage timings. This study used the Python path. The [native replay](../cpu/README.md) measures a different recorded camera task.
