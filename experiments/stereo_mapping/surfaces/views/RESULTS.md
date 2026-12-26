# Fewer incorrect hits at equal retained counts

The view-dependent estimator kept the same number of nearest hits as each other method at 70% retention and made fewer errors in **all 40 simulated camera views**. Across the five test terrains, the mean error among retained hits fell from **0.914% to 0.484%** against the previous disk model, a 47.1% relative reduction. This improvement came in part from discarding more difficult close-range points. A rejected hit leaves an unknown pixel.

Read the [comparison plan](PROTOCOL.md), [method and commands](README.md). These simulated cameras query a completed reconstruction. They do not show what the rover could see during a turn. The recorded check below uses a separate past-only map.

## Matched synthetic results

Both new models used exactly 393,216 training and 196,608 selection examples. Both selected the two-layer network at epoch 17. The camera-independent control reached a selection Brier score of 0.02924 and the view-specific model reached 0.02442. The fitted numerical bundle on the original host has SHA-256 `2025cdbf4b513461235062f4f736059341f549a0220f0fb4cca660ee586620a3`.

A hit fails if the reference is sky, disparity differs by more than 1 px or inferred axial distance differs by more than 10%. Each method retained exactly 4,448,093 hits at its own chosen pixel locations. In aggregate the earlier score retained 41,413 wrong hits, the geometric penalty 41,948, the retrained disk model 40,796 and the view-specific model 21,810. The table pools each site's eight queries and averages equally across sites.

| Terrain | Earlier disk | Fixed penalty | Retrained disk | View-dependent |
| --- | ---: | ---: | ---: | ---: |
| 4111 | 0.801% | 0.782% | 0.794% | 0.480% |
| 4127 | 0.762% | 0.765% | 0.690% | 0.337% |
| 4139 | 0.562% | 0.610% | 0.580% | 0.359% |
| 4153 | 1.425% | 1.479% | 1.269% | 0.530% |
| 4177 | 1.019% | 0.994% | 1.168% | 0.713% |
| **Mean** | **0.914%** | **0.926%** | **0.900%** | **0.484%** |

The raw projection covered 80.80% of the canvas and 16.75% of these hits were wrong. All 70% rankings covered 56.56% of the entire canvas. Mean Brier scores on all hits were 0.03135 for the earlier predictor, 0.03133 for the refitted disk model and 0.02554 for the view-aware model. The corresponding logistic fits lost on selection. The extra geometric cue is useful even compared with refitting on the same new examples.

Ten of the 40 cameras were farther to the side at ±1.35 m with a larger prescribed inward yaw of 0.38 rad. They covered 54.38% of the canvas after filtering. The earlier score had a mean error of 0.723%, the penalty 0.722%, the retrained disk control 0.771% and the new model 0.419%. The worst view for the new ranking was a different camera at terrain 4177, index 43, with 3.91% wrong.

## Missed foreground and unseen surfaces

The model passed all four synthetic criteria, including fewer false accepted hits per unseen finite reference pixel on average. Averages conceal real regressions.

* Of 155,960 unseen finite reference pixels, the new ranking retained only 1,716 and **1,441 were wrong**. The earlier predictor retained 1,879 and 1,633 were wrong. Mean wrong hits per unseen reference pixel fell from 1.172% to 1.009%. The new method increased the wrong unseen count in 12 individual queries. At 4111 index 43, the count rose from 59 to 86.
* Only two test terrains supplied finite reference points within 2 m. Of those 15,045 close pixels, the earlier predictor accepted 9,085 and 694 were wrong. The new ranking accepted **2,470** and 53 were wrong. The view-dependent model preserved much less close-range coverage even at equal overall coverage.
* At a separate confidence threshold 0.95, canvas coverage increased from 58.34% to 60.19% and the accepted error fraction fell from 0.861% to 0.534%. But wrong unseen hits increased from 1,382 to 1,671. The threshold does not guarantee disocclusion is safe to paint.

On the serial arm64 Mac the median / 95th percentile process CPU costs per query were 64.48 / 80.14 ms for disk projection, 43.33 / 53.28 ms for view features and 20.38 / 25.94 ms for filtering. The corresponding loaded-host wall timings were 70.30 / 88.07, 49.27 / 60.28 and 22.03 / 28.78 ms. These measure one query after cloud reconstruction and the camera-independent scores have been computed. They exclude training, mask ranking and simulator checks.

## The demonstration can still hide a close rock

These examples are from the [original 84-pair illustration](README.md#matched-overlays), excluded from training and test site means. The six source support, earlier acceptance, visibility and failure masks were reproduced exactly before the additional overlays were written.

* **View 27** has 6,595 unseen finite pixels. Keeping 105,445 hits in each method, the wrong count fell from 1,047 to 604. Wrong unseen hits fell from 67 to 31. All 31 unseen points retained by the view score were wrong.
* **View 35** has a close outcrop on the left. At equal 70% retention, overall wrong hits fell from 10,580 to 3,526. But wrong unseen hits climbed from 43 to 152. The number of accepted points within 2 m fell from 17,412 to 561. Of the remaining 561, 342 were wrong.
* At the separate 0.95 cutoff in **view 35**, wrong hits fell from 7,366 to 285, with accepted counts 101,862 and 96,585. Of 24,439 reference pixels within 2 m, the earlier model accepted 14,786 and the new model accepted just **27**, of which **26 were wrong**. Showing only retained points could erase the foreground obstacle entirely. Keep rejected areas visibly unknown.

## Transfer to the recorded cart did not pass

The recorded run uses section 08, previously studied in this repository. Of 44 disjoint clips, 41 supplied a query projection. Two failed the left-track check and one had no pose consensus. The clip start indices were 20316, 20441 and 20751 respectively. Each clip started a fresh map using only its 16 earlier measured pairs and the next left exposure for pose. No simulated turns or reference poses entered the recorded test.

There were 5,995,666 projected hits in the 41 accepted queries. The reciprocal matcher established only 3,144 checked hits and just 198 under the strict screen. Two of the 41 queries had no strict reference. Counts in the table are disagreements / accepted **checked hits**. The fixed mask uses 70% of all hits chosen before measuring the reference. The matched ranking selects 70% of each particular checked subset, rounding down. This is a secondary comparison conditional on observing a distinctive stereo patch.

| Method | Main fixed | Main matched | Strict fixed | Strict matched |
| --- | ---: | ---: | ---: | ---: |
| Earlier disk | 29 / 2,128 | 30 / 2,184 | 1 / 125 | 1 / 118 |
| Penalty | 34 / 2,320 | 31 / 2,184 | 2 / 144 | 2 / 118 |
| Retrained disk | 29 / 2,084 | 29 / 2,184 | 1 / 122 | 1 / 118 |
| View-dependent | 10 / 1,922 | 18 / 2,184 | 1 / 107 | 1 / 118 |

The main matched disagreement rate fell from 1.374% to 0.824%, but the strict comparison tied. The view mask captured fewer checked points, 61.13% versus 67.68% in the main screen. At fixed confidence 0.95, the main counts were 34 / 2,723 versus 1 / 1,405. Lower disagreement came with a major reduction in capture. These numbers do not establish full-scene depth quality.

The median / 95th percentile loaded-host wall time to build the 16-pair map, estimate a final pose, score disks and produce the query was 2.168 / 2.512 s per completed clip. Median / p95 process CPU was 2.003 / 2.089 s. This implementation deliberately rebuilds each clip independently.

## Can sparse checks substitute for full truth?

The [matched simulation audit](REFERENCE.md) rebuilt 20 new, past-only 16-frame maps on five other terrains. All completed. The same source and pose estimator used on the cart produced 3,255,097 simulated target hits. The main and strict patch screens checked only 7,752 and 4,129 of them. Here the true surface lets us measure the consequences of both selecting distinctive patches and replacing true depth with a reciprocal disparity estimate.

The table pools counts across all clips. Earlier and view columns use the 70% masks fixed over the complete image before selecting patches. All percentages count wrong sites among the selected hits in that column.

| Reference method | Sites | All hits in sample | Earlier disk | View-dependent |
| --- | ---: | ---: | ---: | ---: |
| Full renderer truth | 3,255,097 | 9.818% | 0.181% | 0.134% |
| Main-sized uniform sample, true depth | 7,752 | 10.101% | 0.164% | 0.073% |
| Main patches, true depth | 7,752 | 2.864% | 0.339% | 0.226% |
| Main patches, patch depth | 7,752 | 1.625% | 0.249% | 0.191% |
| Strict-sized uniform sample, true depth | 4,129 | 9.542% | 0.240% | 0.173% |
| Strict patches, true depth | 4,129 | 1.816% | 0.363% | 0.222% |
| Strict patches, patch depth | 4,129 | 1.187% | 0.297% | 0.159% |

Both screens passed the narrow check of direction and tolerance for the two fixed 70% masks. Each reproduced the direction of the difference on four of five sites. The full comparison had 4,126 versus 3,052 wrong out of 2,278,558 retained hits in each method. The main patch check counted only 14 versus 11. On site 4241 it reversed the comparison. The absolute tolerance of 0.25 percentage points exceeds the rates being compared in the full projection.

Outside that narrow test the bias is substantial. The unfiltered patch error of 1.625% gives little warning of the true 9.818% overall error. At confidence 0.95, the view model's main patch rate was 0.382%, compared with 0.819% over all accepted hits. Keep the synthetic result separate from the cart transfer. The measured direction in simulation cannot prove the corresponding real range error.

## Recommendation

Use the query-dependent ranking as an optional display filter on the tested procedural maps. Preserve rejected pixels as unknown, show the hit and acceptance masks, and retain the hard case beside successful examples. The effect at a fixed threshold depends strongly on the camera and the selected region. The cart comparison failed its integration conditions and supplies no independent survey of the near field.
