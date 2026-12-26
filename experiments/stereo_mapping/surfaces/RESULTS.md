# Rejecting unreliable parts of the completed reconstruction

At the same number of displayed hits, the learned surface ranking reduced the mean wrong-hit rate from **7.70% to 0.64%** across five new procedural sites. It also reduced false acceptance where the source cameras had no matching surface. The improvement there comes from leaving holes. Almost all the unseen surfaces it did try to show were wrong.

## Independent displaced cameras

Follow the [reproduction commands](README.md) and [registered split](PROTOCOL.md). Four training sites supplied 393,216 hits. Two more supplied 196,608 selection hits. Validation Brier was 0.03639 for logistic regression and 0.03025 for the two-layer nonlinear model at epoch 17. The selected numerical package has SHA-256 `07f83788b1b5be9fba558c3dff8d9fb3fce0afb8e8890dadc22a6d7be1935131` on the original machine.

Each held reconstruction used the first 48 stereo pairs and estimated poses from that clip. Six new cameras per site alternated left and right, with a different viewpoint and height from the recorded optical path. Only the requested view relative to the initial frame was given to the renderer. Across 30 views, the nearest oriented disk covered 4,663,110 of 5,898,240 pixels. Every ranker retained the same 3,264,162 pixels **in count**, with pixel identities selected separately by confidence. A rejected foreground leaves a hole.

The table shows the percentage of accepted hits that were wrong. Count false sky and discrepancies above one pixel of disparity or 10% axial error. Retain the top 70% of hits per view, pool counts within a site, then weight the sites equally.

| Site | Canvas retained | Original score | Geometric votes | Logistic | Nonlinear |
| --- | ---: | ---: | ---: | ---: | ---: |
| 347 | 56.33% | 6.272% | 3.462% | 0.865% | 0.324% |
| 349 | 57.27% | 6.623% | 3.347% | 1.025% | 0.506% |
| 353 | 51.53% | 10.395% | 4.467% | 1.554% | 0.699% |
| 359 | 59.57% | 8.388% | 3.849% | 1.417% | 0.907% |
| 367 | 52.00% | 6.822% | 3.244% | 1.320% | 0.751% |
| **Site mean** | **55.34%** | **7.700%** | **3.674%** | **1.236%** | **0.637%** |

The nonlinear model beat both registered heuristic controls at all five sites. Its mean Brier across all supported pixels was 0.03125. The unfiltered cloud covered 79.06% of the canvas with a 14.90% wrong-hit rate. The older fixed display cutoff 0.30 retained 43.79% of the canvas with 5.27% wrong. A learned cutoff 0.95 retained 58.47% with 0.68% wrong. Those last two cutoffs do **not** have equal coverage.

## Errors where no original camera had matching visibility

The [visibility proxy](PROTOCOL.md) found 89,925 finite pixels without a matching surface in either eye at any original instant. The first two percentage columns use **every unseen finite pixel** in the denominator. They are site means. The final column gives pooled counts to make the consequences of abstention clear.

| Equal-retention method | Accepted on unseen | Wrong and accepted on unseen | Wrong / accepted on unseen |
| --- | ---: | ---: | ---: |
| Original score | 20.138% | 19.711% | 16,987 / 17,364 |
| Geometric votes | 9.592% | 9.190% | 8,072 / 8,431 |
| Logistic | 1.659% | 1.491% | 1,295 / 1,440 |
| Nonlinear | 0.743% | 0.660% | **573 / 646** |

The learned method met both registered conditions for displaying this retrospective reconstruction. It estimated almost none of the unseen region. The remaining accepted hits there were mostly erroneous. A qualified display needs to show its mask, and an empty area supplies no evidence of free terrain.

## Illustrative success and failure on the separate 84-frame demonstration

The [overlay files](README.md#display-files) use the full 2027 camera path and match its 1,044,191 cloud rows. Select by `queries[].index`, which is the originating dolly index. These development examples are separate from the five held sites.

* **View 27** looks back from 1.12 m to the right. Intersect `failure`, `unseen` and one of `raw70`, `vote70` or `learned70`. Of 6,595 unseen finite pixels, the incorrect accepted counts fall from 1,906 to 610 to 67. Across the entire view the corresponding wrong-hit counts are 11,190, 4,140 and 1,047.
* **View 35** passes close to a dark outcrop on the left. Even the learned 70% ranking keeps 10,580 wrong hits. At the separate fixed 0.95 cutoff, 7,366 accepted hits are wrong, 7.23% of the selection. Of those, 7,021 have a finite renderer reference within 2 m. Reproduce that subset by intersecting `failure` and `learned95` with reference disparity above 46.56 px, after dividing the uint16 reference image by 256. A visually plausible surface can still have substantial close-range error.

The disk score is fixed before view selection. It cannot change as the same footprint occupies more screen area near the viewer. One simulator, a level dolly and a repeated viewpoint family cannot validate close-range obstacle detection or a real camera rig.

## Cost

Serial fits including reconstruction, visibility evidence and label generation took about 129 s of process CPU and 133 s wall. The held comparison took about 112 s CPU and 123 s wall across all five complete clips on the loaded arm64 Mac. These are offline costs for a completed map.
