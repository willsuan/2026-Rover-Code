# A clear path to the proposed surface

**Keep both confidence scores as diagnostics.** The line-of-sight model rejected many errors on surfaces the source cameras had never seen. The frames-only model still made slightly fewer mistakes at the primary 30% quota. At 70%, the path model did better. Neither supports deployment. The separate depth adjustment also missed its decision rule.

These are [predeclared comparisons](PROTOCOL.md) on original simulated terrain. Confidence estimates refer to the **same robust disparity**, fixed before scoring. Each camera's candidates are pixels where the original coarse map has a hit at an estimated axial depth of at most 3 m. A hit fails on sky, over 1 px disparity error, or over 10% relative axial error. Unsupported reference pixels cannot enter the ranking. They still enter the denominator for close recall.

The [frozen transfer check](BOUNDED.md) uses six further sites, with camera requests anchored to the estimated track.

## Training and coverage

Each refit used the same 187,492 sampled pixels from 16 cameras at six sites. Of these, 84,470 were wrong on the fixed estimate. The validation set used 87,118 samples across eight cameras at three other sites. The earlier view features selected the nonlinear network at epoch 1, frames at epoch 3 and path at epoch 5. Endpoint selected logistic regression. Respective validation Brier losses were 0.1721, 0.1599, 0.1640 and 0.1661. The fitted numerical package had SHA-256 `3dac26a4740c3cb3f7ee8b498f25ece00c6473af12646676518f1bddc6477f5e`.

All eight test maps completed. All 24 requested inspection cameras produced candidates. Of 4,718,592 pixels, 3,312,433 entered the comparison, including 32,912 on sky. There were 3,188,157 true close pixels within 2 m, 2,793,665 among the candidates. There were 71,655 candidate pixels on finite surfaces lacking a matching reference projection in either source eye at any time.

## Fixed-quota results

Each table entry in the two failure columns and the Brier column pools rays within a site then averages the eight sites equally. Count columns pool actual events, so their ratios need not equal the site means. A correct close hit is accepted and passes both error limits on a surface within 2 m. Each method keeps exactly 993,718 rays at the 30% quota and 2,318,692 at 70% after per-camera rounding.

| Method | 30% failure | 70% failure | Brier | Wrong at 30% | Wrong on unseen at 30% | Correct close at 30% |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| Old disk | 39.776% | 45.407% | 0.42583 | 402,543 | 5,394 | 500,606 |
| Old view | 44.784% | 48.697% | 0.37004 | 449,978 | 15,403 | 377,595 |
| Frame agreement rule | 28.575% | 39.793% | 0.31010 | 286,848 | 1,273 | 506,717 |
| Physical rule | 45.968% | 44.560% | 0.46295 | 439,814 | 37,426 | 385,477 |
| Refit view | 26.509% | 39.555% | 0.17283 | 268,974 | 1,281 | 533,613 |
| Frames | **24.540%** | 38.451% | 0.16273 | 246,706 | 679 | 518,147 |
| Endpoint | 25.567% | 38.306% | 0.16273 | 257,347 | 410 | 499,401 |
| Path | 24.574% | **37.802%** | **0.15918** | 247,239 | 132 | 530,953 |

The path score beat the earlier view model at every site and the endpoint refit at seven. Against frames it won on four sites and lost on four. The primary difference of 0.034 percentage points favored frames. Omitting each site in turn changed the path gain from −0.389 to +0.267 percentage points. Against endpoint the same range stayed positive, +0.612 to +1.452 points. These sensitivity ranges are descriptive. Rays and related cameras are highly correlated.

The path score reduced wrong accepted unseen hits at 30% from 679 to 132 compared with frames. That is 0.948% to 0.184% of all 71,655 unseen candidates. This reduction is concentrated at two sites. Seed 4673 fell from 253 to 0 and 4721 from 375 to 58. On 4691 the error count rose from 20 to 68. Every accepted unseen hit at either fixed quota was wrong in this test.

At 70%, frames, endpoint and path accepted 899,040, 896,392 and 883,810 wrong hits. Their wrong unseen counts were 11,805, 9,593 and 10,597. The path score had fewer errors overall than endpoint, but admitted 1,004 more unseen errors. Correct close coverage at 70% for the path model averaged 36.69% of all true close pixels across sites. The 30% mask averaged 17.12%. High rejection carries a substantial cost.

| Site | Candidates | Frames failure at 30% | Endpoint | Path | Unseen candidates | Wrong unseen, frames / path |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| 4651 | 471,130 | 14.518% | 16.021% | 14.467% | 320 | 29 / 0 |
| 4663 | 391,705 | 29.934% | 29.420% | 31.638% | 5,133 | 0 / 4 |
| 4673 | 445,887 | 47.559% | 47.229% | 46.218% | 11,333 | 253 / 0 |
| 4691 | 236,930 | 20.080% | 19.169% | 18.222% | 30,295 | 20 / 68 |
| 4721 | 468,039 | 28.608% | 30.145% | 28.991% | 11,998 | 375 / 58 |
| 4751 | 422,671 | 19.267% | 21.580% | 21.011% | 8,238 | 2 / 2 |
| 4783 | 483,163 | 20.950% | 19.766% | 18.497% | 1,066 | 0 / 0 |
| 4793 | 392,908 | 15.405% | 21.201% | 17.545% | 3,272 | 0 / 0 |

## Thresholds and transfer within the original display

At a fixed score of 0.95 there is no forced acceptance. The table pools counts and errors because several cameras accepted no rays. The old view score was trained on the original voxel estimates. Its calibration need not transfer to the revised geometry. The heuristic rules have no calibrated probability interpretation.

| Score | Accepted | Wrong | Pooled failure | Correct close | Empty cameras |
| --- | ---: | ---: | ---: | ---: | ---: |
| Old view | 136,413 | 23,408 | 17.16% | 28,412 | 0 |
| Refit view | 35,657 | 409 | 1.15% | 8,361 | 8 |
| Frames | 132,208 | 1,960 | 1.48% | 21,125 | 7 |
| Endpoint | 76,599 | 1,080 | 1.41% | 89 | 7 |
| Path | 234,047 | 11,025 | 4.71% | 98,319 | 2 |

The path threshold averaged **5.76% failure by site**, above 5%. The pooled figure alone can mask false confidence. In a separate 84-frame development example, view 35, the same path threshold kept 2,371 close estimates. Of those, **1,106 were wrong**. Both aggregate and individual failures matter.

## Does the slope correction help?

The table averages over sites. Disparity, axial MAE and 5 cm exceedance use shared finite candidate rays. Failure includes sky. This population differs from the earlier [within-2 m comparison](../consensus/RESULTS.md).

| Estimate | Disparity MAE (px) | Axial MAE (cm) | Over 5 cm | Failure |
| --- | ---: | ---: | ---: | ---: |
| Coarse voxel | 33.853 | 23.24 | 56.04% | 81.66% |
| Robust guarded | 27.778 | 17.75 | 22.81% | 49.71% |
| Prior adaptive mixture | 27.481 | 17.56 | 23.56% | 50.78% |
| Bounded adjustment | 27.753 | 17.74 | 22.93% | 50.02% |

The step reduced mean disparity versus robust on each site. The mean improvement was only 0.025 px. It failed to beat adaptive disparity and increased failures versus robust. In development view 35 it reduced wrong candidate hits from 11,070 to 9,935, but on view 27 wrong hits increased from 550 to 567.

## Why some cameras fail

A [post-evaluation audit](diagnose.py) kept every camera in the report. Of 4,426,231 finite reference pixels, 833,593 exceeded the **direct** stereo search range at the query. Earlier cameras can still have observed those surfaces at a greater distance. However, 198,308 reference pixels were at most 0.10 m away axially, beyond the disk rasterizer's near limit. The 16-bit display encoding would saturate at 360,514 reference pixels. The study uses unrounded float data throughout.

At seed 4691 camera 2 the origin was outside the rocks, but a nearby face covered the entire view inside that 0.10 m limit. Its nearest reference point was only 4.94 cm away. The map projected 22,333 candidates, all wrong. That single camera drove site disparity MAE above 115 px. Median site MAE was 6.535 px for robust and 6.516 px after adjustment. A real inspection system needs a physical clearance check and a way to refuse unsupported requests.

The [replayed test contrasts](README.md#recreate-the-best-and-worst-test-contrasts) select individual cameras after evaluation. The largest path gain against frames was 4.218 points, seed 4783 camera 0, from 11,202 to 8,860 wrong of 55,529 kept. The largest loss was 4.886 points, seed 4663 camera 2, from 4,470 to 6,100 wrong of 33,362 kept. The latter also has a point at pixel (155, 130) with a path score of 0.061 even though measured and reference disparity both round to 40.12 px. High and low scores can both mislead.

## Serial cost

These timings describe one CPU worker on the same arm64 host. The 24 cameras vary in candidate density. Building and simulating each 64-frame source sequence took a median 27.05 CPU seconds or 30.00 wall seconds. Inspection includes computing common geometry and baseline inputs. The final row includes the path network, all other fitted scores and deterministic sorting for every control.

| Stage | CPU median / p95 ms | Wall median / p95 ms |
| --- | ---: | ---: |
| Geometric proposals | 1,068.69 / 1,641.63 | 1,186.19 / 1,822.34 |
| View and frame evidence | 109.59 / 143.66 | 120.11 / 178.87 |
| Native visibility check | 218.15 / 367.07 | 230.65 / 412.53 |
| Remaining checks | 18.50 / 30.02 | 19.73 / 31.91 |
| Inspection subtotal | 1,414.49 / 2,188.69 | 1,563.80 / 2,447.56 |
| Path network alone | 17.17 / 26.11 | 18.15 / 31.15 |
| All scores and masks | 322.74 / 474.33 | 342.04 / 537.65 |

This is an offline method. The timings exclude the later label pass and all file output. Correlated source poses and disparities can create persistent false surfaces. These simulated measurements do not establish accuracy on a rover.
