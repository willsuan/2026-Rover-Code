# What the image model learned

**Use for replay experiments. Keep the original tracker as the default.** With a good estimate of the change in viewpoint, the learned model improves brightness prediction on a separate real recording. Repeating the last motion produces much worse image predictions and unreliable intervals. The resulting gain in the primary independent odometry metric was about 1.4 mm over a 10 m window. Running additional stereo processing to obtain that difference is hard to justify.

The [protocol](PROTOCOL.md) fixed the methods before evaluation on [Devon Island section 08](https://asrl.utias.utoronto.ca/datasets/devon-island-rover-navigation/rover-traverse.html). On this earlier section of the same pushcart traverse, the sensor, operators and terrain are related to the training and development recordings. These measurements do not establish transfer to a rover. No CU camera or onboard compute was used.

## Image comparison

Models used 1,119,271 training points from section 21 and 531,068 selection points from section 22. The selected epochs were 4 for the full model, 2 for the appearance-only variant and 9 without motion inputs. An independent training run reproduced all numeric exports and epoch histories. Each test interval is one observation, even when millions of pixels contribute.

| Method | Given motion, common | Given motion, entire | Prior only, common | Prior only, entire |
| --- | ---: | ---: | ---: | ---: |
| Carry the last image | 18.201 | 16.559 | 18.270 | 16.632 |
| Pure rotation | 16.599 | 13.968 | 17.671 | 16.907 |
| Stereo | 6.568 | 7.665 | 18.387 | 16.763 |
| Stereo with smoothing | 7.165 | 8.119 | 18.023 | 16.475 |
| Smoothed subpixel peak | 7.135 | 8.095 | 17.984 | 16.445 |
| Robust linear | 5.950 | 7.086 | 17.493 | 16.044 |
| Neural, appearance only | 5.833 | 7.023 | 17.319 | 15.921 |
| Neural, no motion features | 6.284 | 7.427 | 17.788 | 16.280 |
| Neural, full | **5.736** | **6.895** | 17.324 | 15.929 |

All values are mean absolute errors in a 0–255 grayscale image. The common mask was 75.32% of the canvas for the 430 conditional images and 75.49% for the 428 prior forecasts. The entire image comparison carries the previous pixel in holes, and counts errors there. No carried point provides geometric evidence. Reprojection and occlusion vary between modes, so compare methods **within each column**.

* **Given motion** means the relative camera pose was estimated using both image pairs. On common pixels the full model improved over linear by 0.214 levels (descriptive paired block interval 0.140–0.300) and over the neural appearance model by 0.097 (0.079–0.115). The full model contributed new measurements at 77.10% of target pixels.
* **Prior only** means the previous movement is repeated. On common pixels the full model improved over linear by 0.169 levels (0.088–0.259). It was 0.005 worse than appearance only (−0.001 to +0.011). The 0.703 reduction over copying on the entire image (0.491–0.906) did not hold on the development section, where copying scored 17.32 versus 18.93 for the full model. Motion uncertainty dominates the difference between architectures.

For the separate ray comparison, 1,715 measured increments yielded 12,586,688 common source points. Given motion, the full model scored 3.276 versus 3.736 linear and 5.265 stereo at each method's own predicted coordinates. The nominal 90% intervals covered 96.57% of measurements. On 1,712 prior-only intervals (12,558,871 points), the full model scored 16.009 versus 16.192 linear and 15.581 for copying. Coverage fell to **54.04%**. Uncertainty about brightness under a supplied movement cannot account for uncertainty about that movement itself.

## Independent position comparison

[Local direct refinement](ALIGNMENT.md) was evaluated separately from image quality. All methods kept the same 1,715 accepted intervals. Three capture gaps (5.55, 229.92 and 5.30 s) break the chain. The reference spans 439.98 m. No full-trajectory endpoint is reported. The 1,414 valid 10 m windows overlap and provide no independent heading reference.

| Camera estimate | 1 m p95 | 5 m p95 | 10 m median | 10 m p95 | 25 m p95 |
| --- | ---: | ---: | ---: | ---: | ---: |
| Original stereo | 36.4 | 60.9 | 65.6 | 93.2 | 193.4 |
| Direct, fixed range and dispersion | 38.7 | 72.8 | 89.6 | 117.7 | 247.5 |
| Direct, robust linear | 39.0 | 77.6 | 98.0 | 126.3 | 271.5 |
| Direct, appearance only | 38.3 | 71.4 | 87.2 | 115.4 | 246.1 |
| Direct, full | 35.9 | 59.8 | 64.1 | 91.8 | 188.0 |

Values are absolute chord-length errors in mm at surveyed arc-length windows. The full method's 25 m median was 156.1 mm versus 155.7 mm for the original. All four direct approaches passed their image-consistency checks on every accepted interval. That check alone would have admitted methods that lost accuracy.

By contrast, the 124.74 m development sequence was continuous. Its visual-only endpoint error fell from 5.96 m to 3.28 m with the full correction, or rose to 6.17 m with fixed direct refinement. With inclinometer assistance, the original achieved 1.35 m, linear 1.15 m and the full model 1.21 m. Requiring improvement on a separate route before integration prevented overinterpreting that single endpoint.

## What to verify on the actual rig

Use synchronized left/right exposures, device depth and motion estimates with measured camera mounting and an independent survey. Compare the original tracker with the learned correction under vibration, roll, shadows and glare. Keep the test blind to the reference until every rejection and correction is recorded. Measure capture-to-estimate latency, the rate of broken chains and true 3D displacement. Keep synthetic image generation disconnected from obstacle clearance and arrival verification.
