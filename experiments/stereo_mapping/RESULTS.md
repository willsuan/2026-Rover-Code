# What the withheld camera saw

The temporal filter improved image prediction on both reserved [Devon Island](https://asrl.utias.utoronto.ca/datasets/devon-island-rover-navigation/rover-traverse.html) sections. Across **4,207 isolated missing exposures**, the filter reduced whole-frame error by **10.2% and 6.8%** against robust linear regression on the same inputs. With the same learned filter, adding recurrent geometry lowered error by **5.7% and 4.6%** over retaining only the most recent complete pair. Depth consistency got worse, particularly on section 12.

Use this result for offline camera replay. The predictor sees the current left picture, a calibrated rig and the previous stereo history. It cannot forecast an unobserved change of course. The learned output supplies no independent evidence about free space. This recording used a hand-pushed stereo cart. It says little about motion under power, CU optics, vibration or a rover's onboard deadlines.

## Matched image comparison

The [protocol](PROTOCOL.md) and [selected configuration](SELECTION.md) fixed the roles of the recordings before replay. The model used 757,760 fitting sites from section 21 and 215,040 selection sites from section 22. Sections 20 and 12 were reserved for this task. They share a traverse and camera installation and have appeared in other studies in this repository.

Values are mean absolute intensity errors in a 0–255 image, first averaged over pixels within a frame, then equally across frames. Lower is better. The entire-canvas score includes the previous right pixel wherever geometry is missing or tracking is refused. The common comparison takes the intersection of both projected supports and excludes complete refusals. The predictions are floating point before display rounding.

| Appearance and geometry | 20 entire | 12 entire | 20 common | 12 common |
| --- | ---: | ---: | ---: | ---: |
| Carry the previous right | 21.167 | 18.937 | 21.760 | 19.988 |
| Copy the current left | 25.276 | 19.049 | 27.274 | 21.480 |
| Current left, one-pair geometry | 9.394 | 10.119 | 7.830 | 8.662 |
| Current left, fused geometry | 9.205 | 10.058 | 7.853 | 8.732 |
| Warp previous right, fused geometry | 10.154 | 9.482 | 9.025 | 8.121 |
| Robust linear, fused geometry | 5.339 | 5.910 | 3.336 | 3.564 |
| Learned patch, fused geometry | 5.937 | 6.828 | 4.036 | 4.688 |
| Temporal filter, one-pair geometry | 5.082 | 5.770 | 2.744 | 3.070 |
| **Temporal filter, fused geometry** | **4.795** | **5.507** | **2.708** | **3.045** |

The filter has 2,186 fitted network coefficients and 48 normalization values. It mixes local and historical samples with learned weights, then applies a bounded brightness correction. Directly using the previous right exposure after a geometric warp was weak. Comparing correspondences against both previous cameras helped the learned predictor across the full recording.

| Whole-frame reduction with temporal filtering and fusion | 20 | 12 |
| --- | ---: | ---: |
| Relative to robust linear | 0.544 [0.515, 0.572] | 0.404 [0.391, 0.416] |
| Relative to the learned local patch | 1.142 [0.952, 1.378] | 1.321 [1.190, 1.470] |
| Relative to the same temporal filter with one-pair geometry | 0.287 [0.243, 0.330] | 0.263 [0.234, 0.294] |

Brackets give descriptive 95% intervals from 3,000 circular moving-block resamples of 32 successive trials within each section. Adjacent frames are related. Two stretches of one traverse cannot quantify variation across new field sites.

## Failure cases and observation coverage

* **Section 20** had 1,442 accepted intervals. The temporal model improved on linear in all of them. Simply carrying the previous right was better on 89 intervals. On those intervals, the previous and current right images already differed by at most 1.071 gray levels on average. The largest loss to carrying was 0.133.
* **Section 12** had 2,765 eligible intervals. Five failed the left-track distribution check, at indices 28793, 28946, 29165, 29251 and 29847. The scoring retained these failures with the carry fallback. The temporal model beat linear on 2,759 trials, lost on one and tied on five. At 29251 the carry fallback scored about 25.4 versus 18.0 for copying the current left.
* Recurrent geometry raised mean projected coverage from **84.66% to 86.69%** on 20 and **77.75% to 80.34%** on 12. The common support fractions including refusals were 84.64% and 77.64%. The learned filter gained just 0.035 and 0.025 levels from the map on common pixels. The larger whole-image advantage includes the benefit of a wider support.

## Image uncertainty and geometric disagreement

Compare the same temporal errors at 70% retention on each common frame. With low predicted temporal error as the ranking, the retained error was **1.960 and 2.376**. Low local texture yielded 2.139 and 2.557. High fusion weight yielded 2.696 and 2.756. Ranking by the local patch network's scale came close at 1.987 and 2.427. Nominal central 90% Laplace intervals covered 94.00% and 93.04% of common pixels, with mean half-widths 6.64 and 7.29 levels. These statistics concern brightness on observed rays.

For a separate check, reveal the actual right image, run the same stereo matcher on the current pair and compare the resulting projected disparities. Require shared support with the new measured field. Depth references and predictions can share calibration and matching biases.

| Section | Shared canvas | One-pair error (px) | Fused error (px) | One-pair >1 px | Fused >1 px |
| --- | ---: | ---: | ---: | ---: | ---: |
| 20 | 76.42% | 0.1055 | 0.1058 | 0.102% | 0.104% |
| 12 | 72.14% | 0.1720 | 0.2082 | 1.361% | 1.386% |

On section 12 only 32 of the 2,760 accepted frames improved this mean disparity discrepancy with fusion. The image result therefore cannot be used as a claim of more accurate depth. Obtain synchronized independent range and survey evidence on the actual rig before considering a geometric use.

## Cost of the reference

The original loaded-host comparison used one OpenCV thread and limited the numerical libraries to one. Median wall time for prediction and the separate measured stereo update together was 354 ms on 20 and 279 ms on 12. The 95th percentiles were 755 and 393 ms. Reading the archive and scoring controls were excluded. The [native timing protocol](cpu/README.md) pairs both paths on the same decoded inputs and verifies the outputs against this evaluation.

The [paired replay](cpu/README.md#paired-measurements) subsequently measured **2.20× and 2.09×** speedups in median prediction CPU time with C++17 and Accelerate. Both implementations produced identical depth histories and pose decisions. Measured stereo updates still cost about 59 ms of CPU per frame. The independent position survey found 13.76 m horizontal drift over the 290.63 m continuous route. The five interruptions on the other section precluded a continuous endpoint.
