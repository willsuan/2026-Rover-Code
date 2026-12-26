# Transfer to bounded camera requests

The frozen path score performed best at 30% retention in this [secondary trial](TRANSFER.md). Averaging the path and frames-only scores improved the wider 70% quota but **failed the predeclared rule** for choosing the mean. These results are separate from the much harder [close camera comparison](RESULTS.md). The terrain and camera distribution both changed.

## Camera placement

All six new 64-frame maps and all 24 requested cameras completed. No model was refit. For each side, the requested camera moves 0.50 m and turns 0.58 rad from an estimated anchor at frame 16 or 48. The query reference uses its true source anchor. The median discrepancy in camera position was 9.59 mm, with a 16.35 mm maximum. Median rotation discrepancy was 0.126°, maximum 0.226°. These are simulated trajectory deviations.

The closest reference surface was at 1.411 m axial distance. All 3,891,081 finite reference pixels were inside the direct disparity search cap. There were 4,718,592 image pixels in total, of which 761,423 qualified for this ranking by the **original estimated hit within 3 m**. There were 746 candidates on sky. Of all 138,659 reference pixels within 2 m, 137,174 were candidates. There were 21,091 candidates on previously unseen finite surfaces.

## Retaining a fixed number of hits

Failure is more than 1 px disparity error, more than 10% relative axial error, or a hit on sky. Each model retains exactly 228,415 rays over all 30% masks, 532,986 over all 70% masks. Failure rates and Brier loss below average sites equally. Counts pool every camera. Every ranking uses the same robust disparity field.

| Score | 30% failure | 70% failure | Brier | Wrong at 30% | Of those, unseen | Correct close at 30% |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| Old disk | 1.5940% | 3.1940% | 0.07782 | 3,673 | 393 | 62,776 |
| Old view | 1.4879% | 4.2460% | 0.16130 | 3,455 | 236 | 34,413 |
| Frame agreement rule | 1.0202% | 2.7481% | 0.11012 | 2,333 | 617 | 40,664 |
| Physical rule | 2.6645% | 4.7447% | 0.39461 | 6,060 | 335 | 45,885 |
| Refit view | 0.7506% | 2.4803% | 0.08031 | 1,668 | 240 | 44,832 |
| Frames | 0.5594% | 1.7401% | **0.05426** | 1,293 | 222 | 42,801 |
| Endpoint | 0.9979% | 2.4402% | 0.06845 | 2,267 | 26 | 41,212 |
| Path | **0.4449%** | 1.7061% | 0.06170 | 1,005 | 1 | 49,515 |
| Arithmetic mean | 0.4590% | **1.6278%** | 0.05496 | 1,037 | 33 | 46,222 |
| Minimum | 0.4915% | 1.7241% | 0.06115 | 1,113 | 80 | 44,081 |

At 30%, path reduced wrong unseen acceptances from 222 to one versus frames across 21,091 unseen candidates. This came entirely from two sites. Seed 4889 improved from 187 to zero and 4831 from 35 to one. The four remaining sites had none under either method. The path score recovered 49,515 correct close hits, but also accepted 385 wrong close hits versus 187 with frames. Higher recall can come with more close-range mistakes.

| Site | True close pixels | Candidates | Frames failure at 30% | Path | Mean |
| --- | ---: | ---: | ---: | ---: | ---: |
| 4813 | 39,019 | 123,071 | 1.1349% | 1.1539% | 1.1105% |
| 4831 | 43,725 | 122,794 | 1.2949% | 0.9094% | 1.0913% |
| 4847 | 2,141 | 107,242 | 0.0373% | 0.0249% | 0.0404% |
| 4871 | 2,394 | 119,835 | 0.1502% | 0.2476% | 0.1725% |
| 4889 | 51,378 | 151,430 | 0.6318% | 0.2267% | 0.2443% |
| 4903 | 2 | 137,051 | 0.1070% | 0.1070% | 0.0949% |

The proposed mean won against frames on four sites but against path on only three. It failed both the primary rate and Brier requirements. At 70% retention the mean had 8,347 errors, fewer than path with 8,728 and frames with 9,011. On previously unseen candidates at 70%, there were 1,160 wrong hits with the mean, 776 with path and 2,153 with frames. Of all 138,659 close reference pixels, the path score recovered 110,796 correct surfaces at 70%. With equal weight per site, correct close recall was 62.29%, sensitive to sites with very few close surfaces.

## Fixed confidence and geometry

At 0.95 these four scores all accepted some hits in every query. Coverage differs, so a lower failure rate alone cannot identify a preferred threshold. The worst path threshold camera at seed 4903, source 48, left side, produced 1,617 wrong of 34,341 accepted. Among the heuristic controls, the physical rule accepted nothing at 0.95.

| Score | Accepted | Wrong | Wrong unseen | Correct close | Site mean failure |
| --- | ---: | ---: | ---: | ---: | ---: |
| Frames | 421,223 | 3,013 | 326 | 62,636 | 0.7422% |
| Path | 522,077 | 7,343 | 112 | 102,379 | 1.4350% |
| Arithmetic mean | 468,457 | 4,004 | 120 | 82,329 | 0.8805% |
| Minimum | 402,383 | 2,447 | 85 | 61,309 | 0.6533% |

Without any acceptance step, the geometric comparison below uses all candidates for failure and only finite candidates for disparity and axial errors. The robust rule has the smallest mean absolute errors. The bounded correction yields slightly fewer failures overall while increasing failures on close hits. Preserve the original estimates for comparison.

| Estimate | Disparity MAE (px) | Axial MAE (cm) | Failure | Over 5 cm |
| --- | ---: | ---: | ---: | ---: |
| Coarse voxel | 1.258 | 11.91 | 26.63% | 27.56% |
| Robust guarded | 0.748 | 8.25 | 8.92% | 11.38% |
| Prior adaptive mixture | 0.893 | 9.05 | 10.50% | 14.73% |
| Bounded adjustment | 0.755 | 8.26 | 8.70% | 11.09% |

This comparison used one CPU worker. All proposal, scoring and ranking work after map construction took a median 642.23 CPU ms or 651.14 wall ms per request, p95 1,037.05 and 1,165.15 ms. The two combinations and their masks account for a median 9.81 CPU ms or 10.15 wall ms of that total. None of these measurements covers vehicle actuation, actual camera mount clearance or real terrain.

[Reproduction commands](README.md#transfer-to-camera-requests-along-the-measured-track)
