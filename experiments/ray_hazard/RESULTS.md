# Detecting a low obstacle and deciding whether to grip

**The paired model found more supported obstacle rays. The extra grip veto did little for nominal contacts.** On a separate physical simulation it withheld three useful transfers and left both nominal collisions unchanged. Keep the detector as a cue for inspection. It is a poor replacement for checking the entire swept volume.

[Protocol](PROTOCOL.md) · [Run the experiment](README.md) · [Reproduction digests](SHA256SUMS) · [Coupled camera changes](../active_grasp/RESULTS.md#what-happened-with-a-disturbed-camera)

## Which obstacle rays were visible?

All 192 held nominal small-block scenes contributed data to each region. The clean synthetic renderer provided 2,729 visible top rays, of which 2,267 had shared support. Nearby table support was 32,574 of 39,549 rays. Across the whole image it was 8,107,595 of 9,830,400. An unsupported top cannot be recovered from this comparison. All methods used the same supported rays.

We calibrated a separate threshold for each method on 16,316 nearby table rays from 96 other scenes. The nominal calibration budget was 1% false alerts. The new models threshold their learned occupancy score. The earlier readers threshold the reconstructed height. These are **per-ray** measurements, averaged within a scene and then across scenes. They cannot give the probability of detecting a whole obstacle.

| Method | Nominal top alerts | Nominal nearby | Pattern top alerts | Pattern nearby | Nominal MSE, all mm² | Nominal MSE, top mm² | Top bias mm |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| Raw average | 25.28% | 1.02% | 25.28% | 1.02% | 15.248 | 13.798 | 0.00 |
| Prior temporal | 23.39% | 1.01% | 23.39% | 1.01% | 16.185 | 14.643 | −0.04 |
| Fixed color | 58.83% | 1.06% | 58.07% | 1.96% | 2.479 | 6.277 | −1.42 |
| Fixed joint | 74.51% | 1.24% | 74.05% | 3.27% | 2.561 | 5.968 | −1.12 |
| Earlier learned kernel | 37.26% | 1.21% | 50.11% | 2.77% | 0.657 | 18.522 | −3.61 |
| Uniform sampling | 41.05% | 1.07% | 45.48% | 1.91% | **0.230** | 41.750 | −6.24 |
| Focused, one view | 87.71% | 1.06% | 89.85% | 6.59% | 0.263 | 9.855 | −1.80 |
| Focused, depth only | 71.11% | 1.30% | 71.11% | 1.30% | 0.368 | 8.853 | −1.59 |
| Paired, clean training only | 91.60% | 1.17% | 98.04% | 35.01% | 0.306 | **3.877** | −0.59 |
| Paired, augmented | **90.11%** | 1.02% | **90.01%** | 2.62% | 0.246 | 6.460 | −1.23 |

Against fixed joint the primary mean gain on tops was **15.60 percentage points** (95% paired interval 12.80 to 18.56). It rose in 134 scenes and fell in 15. Nearby false alerts fell by 0.22 points (0.07 to 0.37). Against the focused one-view model, the top gain was 2.40 points (0.93 to 3.93). The larger improvement over fixed joint combines changes in supervision, sampling, modeling and inputs. Using another view explains only a portion of the observed difference.

Camera-fixed color interference left the paired sensitivity high while nearby alerts more than doubled. The increase for the clean-trained network was much larger. Against one view the augmented paired model changed top sensitivity by +0.17 points (−0.94 to +1.33) and nearby false alerts by −3.97 points (−4.29 to −3.66). The augmented predictors saw other realizations from the same interference family during fitting.

## Height accuracy is a different task

On nominal small blocks, top height MSE changed by +0.49 mm² (−0.44 to +1.35) between paired and fixed joint. Simply thresholding height at 4 mm marked 77.54% of tops and 0.27% of nearby table rays for the paired predictor. The fixed joint values were 76.59% and 1.44%. The two-output model can assign high obstacle evidence while still underestimating absolute height.

Uniform sampling had the lowest nominal whole-frame error and flattened most small tops. Only 4.03% of those estimates reached 4 mm. A whole-image loss dominated by table measurements gives little information about the quality of narrow elevated surfaces.

### Different obstacle dimensions

A further 144 starts split equally into lower, broader blocks and tall, thin blocks. Each subset has 72 contributing scenes. Lower blocks had shared top support for 5,235 of 6,424 visible rays. Thin blocks had 537 of 645. The combined count was 5,772 of 7,069. The combined row is a summary of these two groups.

| Subset and method | Top alerts | Nearby alerts | Top MSE mm² | Top bias mm | Pattern top alerts | Pattern nearby |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| Low, joint | 95.27% | 1.95% | 4.47 | −0.68 | 94.03% | 4.02% |
| Low, paired | 97.82% | 1.68% | 5.85 | −0.78 | 98.09% | 3.41% |
| Thin, joint | 100% | 1.76% | 17.30 | −2.55 | 100% | 3.65% |
| Thin, paired | 99.54% | 1.23% | 50.79 | −6.36 | 99.77% | 2.93% |
| Combined, joint | 97.64% | 1.86% | 10.89 | −1.61 | 97.01% | 3.83% |
| Combined, paired | 98.68% | 1.45% | 28.32 | −3.57 | 98.93% | 3.17% |

The thin-block error makes the limitation especially clear. An elevated surface warning gives no reliable estimate of how far a moving pad must clear the obstacle.

## What happened to the grip?

A second calibration used 288 nominal unobstructed scenes. Of those, 195 had eligible nine-exposure proposals, all with enough two-eye strip coverage. Rank 187 set a separate nominal 5% withdrawal threshold on the maximum score for each proposal. No threshold was adjusted after inspecting a physical failure. The held proposals came from the [earlier fault trial](../active_grasp/FAULTS.md). The new checks could only withdraw a proposed transfer. Every retained command reused its prior simulation.

The small-block group had 144 starts per condition. For both nominal and patterned RGB, 75 of the 76 proposals used nine exposures and had adequate two-eye coverage. The other proposal and all earlier holds stayed fixed. Each cell gives **holds / verified / contacts**, then **within 5 / within 10 mm**. No grip was lost, no fixture was refused and there were no other transfer failures. All conditions reobserve the same starts.

| Added check | Nominal | Pattern |
| --- | ---: | ---: |
| None | 68 / 74 / 2 · 63 / 65 | 68 / 73 / 3 · 64 / 66 |
| Raw average | 74 / 68 / 2 · 58 / 60 | 76 / 65 / 3 · 57 / 59 |
| Fixed joint | 69 / 73 / 2 · 62 / 64 | 94 / 48 / 2 · 41 / 43 |
| Earlier learned kernel | 71 / 71 / 2 · 60 / 62 | 85 / 56 / 3 · 49 / 51 |
| Uniform | 71 / 71 / 2 · 60 / 62 | 85 / 56 / 3 · 48 / 50 |
| One view | 71 / 71 / 2 · 61 / 63 | 129 / 15 / 0 · 12 / 13 |
| Depth only | 73 / 69 / 2 · 59 / 61 | 74 / 67 / 3 · 59 / 61 |
| Paired clean training | 74 / 68 / 2 · 59 / 61 | 143 / 1 / 0 · 1 / 1 |
| Paired augmented | 71 / 71 / 2 · 61 / 63 | 102 / 41 / 1 · 37 / 38 |

The paired model changed nominal completions by −2.08 points (−4.86 to 0). It retained both collisions, involving the handle and stem late in the transfer. The screen samples evidence near the proposed finger strips. It does not reason about the later swept path of the entire tool.

Under interference the paired check withheld 34 more requests. It removed the left-pad and handle contacts yet retained the stem contact on seed 1284100078. The contact change was −1.39 points (−3.47 to 0) and the completion change was **−22.22 points** (−29.17 to −15.28). The one-view and clean-trained checks removed every interference contact by withholding most proposals. The nominal calibration did not control refusal under this shift.

The remaining conditions below show only the placed and paired methods. Each row has 144 starts, no unintended contacts, no other failures, and no losses. Every transfer therefore verified. `Eligible` counts proposed grips with nine observations in both eyes. All had adequate coverage.

| Group | Eligible | Placed verified · 5 / 10 mm | Paired verified · 5 / 10 mm |
| --- | ---: | ---: | ---: |
| Small, late depth shift | 2 | 3 · 3 / 3 | 3 · 3 / 3 |
| Small, shift and pattern | 1 | 2 · 2 / 2 | 2 · 2 / 2 |
| Mixed, nominal | 5 | 88 · 82 / 84 | 87 · 81 / 83 |
| Mixed, pattern | 4 | 77 · 71 / 73 | 77 · 71 / 73 |
| Mixed, late depth shift | 0 | 83 · 77 / 79 | 83 · 77 / 79 |
| Mixed, shift and pattern | 0 | 73 · 67 / 69 | 73 · 67 / 69 |

The mixed group offers few opportunities to test any extra veto. The initial motion check already declined most small-block cases with changing depth. All 72 non-targets were withheld by every method in every condition. The supplied score keeps each comparison and its event counts separate. Intervals use 4,000 paired resamples by start.

## Compute cost

The paired network has 3,698 parameters. On one host thread, 24 warmed calls measured full-field extraction and prediction on prepared paired images. Median / 95th-percentile CPU time was 24.72 / 29.86 ms for features, 13.31 / 18.10 ms for inference, and 39.10 / 43.95 ms for their sum. Wall time for both was 39.61 / 44.44 ms. The calls excluded camera capture, earlier grasp processing, training, file access and simulation. These figures cannot establish deployment latency.

This evaluation used one renderer, one tool family and synthetic noise. A useful next measurement would pair calibrated real images with independent surface heights and logged contact locations. The model cannot certify space that neither camera observed.
