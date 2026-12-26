# Predicted disparity and reciprocal patch measurements

This **retrospective disagreement check** has no independent range survey. The [original completion study](../completion/RESULTS.md) already used these section 08 blocks to score brightness. This separate [registered comparison](PROTOCOL.md) uses a different matcher and a smaller set of rays. Neither learned correction nor the current right exposure changes the forecast pose or the prior map.

## How much to trust the patch reference

The procedural illustration provides one way to check the measurement itself. Across 84 original pairs on terrain 2027, the matcher found 40,320 candidate corners. The two screens trade coverage for accuracy. Errors below compare the accepted patches with finite procedural depth at the same right-hand pixel centres. The renderer reference is quantized to 1/256 px.

| Screen | Accepted | Finite reference | MAE (px) | 95th percentile (px) | Over 1 px | Axial error over 10% |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| Main | 33,422 | 33,342 | 0.1725 | 0.4582 | 629 | 832 |
| Strict | 17,188 | 17,137 | 0.1105 | 0.3166 | 84 | 168 |

The stricter set includes 51 selected patches at a sky pixel. A corner's spatial footprint can span a silhouette. Reciprocal agreement does not guarantee a valid surface at that pixel. The reference itself has errors large enough to matter when comparing fractions of a pixel. These numbers cannot set a precision bound for a different camera on Devon Island.

## Fit and scope

The training pass used 69,198 shared patch labels from 370 section 21 intervals. It chose epoch 14 on 11,931 labels from 105 section 22 intervals. The training median bias was +0.06109 px. The [same architecture](../quality.py) as the synthetic geometry model was fitted from scratch using only the recorded patch supervision. Its numerical package has SHA-256 `de1542501e5f8efdc06e22385c3b78c66b42437452fb0366352f8ea60404dec3` on the original host.

Section 08 had 11 blocks, three capture gaps and six tracking refusals. Both estimates were available on 182,615,828 common projected pixels across the same 1,155 accepted frames as the appearance replay. The matcher queried 554,400 corners and accepted 98,043 candidate labels. Of those, 97,290 landed on common support, just **0.0533% of the projected rays**. The strict screen accepted 9,456 candidates and checked 9,276 shared sites (0.0051%). No claim about other pixels follows.

## Disparity agreement

The fitted correction passed the predeclared criteria on these sparse checks. Relative to raw fused disparity, mean absolute disagreement fell 20.5% on the main set and 21.1% on the strict set. Relative to the strongest control, robust affine correction, the improvements were much smaller at **1.7% and 3.1%**. The main-set gain over affine is 0.0029 px. That difference is small compared with the patch reference's own error on the procedural check.

Each column averages per-frame values over nonempty accepted frames. The axial column gives the fraction over 10% inferred axial difference from the patch disparity. The procedural control uses the frozen simulated-terrain model with no adaptation.

| Method | Main MAE (px) | Main >1 px | Main axial | Strict MAE (px) | Strict >1 px | Strict axial |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| One-pair projection | 0.1968 | 0.177% | 3.327% | 0.1803 | 0.282% | 14.028% |
| Fused projection | 0.2175 | 0.234% | 3.195% | 0.1971 | 0.289% | 13.809% |
| Median bias | 0.1957 | 0.177% | 3.256% | 0.1918 | 0.219% | 14.794% |
| Robust affine | 0.1758 | 0.200% | 2.780% | 0.1605 | 0.305% | 11.106% |
| Procedural only | 0.2857 | 1.921% | 4.816% | 0.2433 | 1.631% | 18.829% |
| **Fitted to recorded patches** | **0.1729** | **0.161%** | **2.644%** | **0.1555** | **0.223%** | **10.850%** |

The recorded correction improved on affine in 9 of 11 blocks on both screens. Against both uncorrected projections it improved MAE in all 11 main blocks and 10 of 11 strict blocks. It did lose to raw fusion on 131 individual main frames. At index 20521, the 59 checked rays went from 0.2254 to 0.4098 px. The strict median-bias control had fewer events above 1 px than the fitted correction.

At least one main match appeared on every accepted frame, with a median of 72. Strict matches appeared on only 1,080 frames with a median of six among nonempty frames. Eighty of these had a single match. With equal weight per checked point instead, the main affine and recorded-network errors were 0.1717 and 0.1685 px, and the strict errors were 0.1492 and 0.1437 px. This secondary weighting does not alter the choice.

## Ranking the original fused rays

The reliability output scores uncorrected fused predictions. Disagreement means over 1 px error **or** over 10% axial difference. The comparison retains the lowest-risk 70% of checked rays within each frame, rounded down with at least one ray kept on each nonempty frame. The main and strict rows therefore cover 67,588 and 6,090 retained points.

| Screen | All checked | High fusion weight | High texture | Low brightness uncertainty | Procedural score | Recorded patch score |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| Main | 3.429% | 4.081% | 3.464% | 3.555% | 3.035% | **0.729%** |
| Strict | 14.098% | 10.619% | 19.351% | 8.363% | 18.834% | **4.318%** |

Both ranking comparisons passed. At a separate confidence threshold 0.95, the recorded model retained a mean 81.98% and 62.87% of the checked pixels, with mean disagreement among accepted pixels of 0.486% and 1.587%. Pooled counts were 388 of 78,559 and 89 of 4,992. Thirty-five strict frames with labels accepted none. The main Brier score fell from 0.1359 for the procedural scorer to 0.0244. The strict score fell from 0.2011 to 0.0646.

The two screens select different populations. Better correlations alone do not make the projected geometry closer. Giving every checked ray equal weight yielded 0.796% and 5.681% disagreement among the retained points, compared with 3.119% and 9.245% for the strongest alternatives. These remain conditional results on distinctive points. They cannot calibrate a whole-image acceptance threshold.

## Serial cost and recommendation

The recorded replay used the native Accelerate base on the same arm64 Mac and one CPU worker. This diagnostic rebuilds the temporal descriptors after the base prediction so that it can verify the base unchanged. The comparator also computes additional controls outside these timed intervals.

| Stage | Process CPU median / p95 ms | Wall median / p95 ms |
| --- | ---: | ---: |
| Base camera predictor | 63.77 / 82.48 | 69.22 / 112.40 |
| Common support and descriptors | 19.22 / 26.16 | 21.36 / 33.30 |
| Patch-trained model on all common rays | 23.79 / 29.88 | 26.23 / 39.46 |
| Later patch measurements | 14.18 / 19.32 | 15.71 / 24.28 |

Use the learned ranking and correction for **offline discrepancy inspection**, with the support and patch-selection biases clearly shown. Keep the measured depth field unchanged. The direct procedural correction increased disagreement on both screens. The recorded correction can learn the reference matcher's biases. Before considering a navigation use, collect independent synchronized depth references that also cover weak texture, missing projections and close occlusion boundaries.
