# What the lower rate bought

[Reproduce](README.md) · [Criteria fixed before scoring](PROTOCOL.md) · [Choice made on development motions](SELECTION.md) · [Timing design](TIMING.md) · [Passive reader](../../tools/rover_lab/keyframe_review.md)

**Retain the 10 Hz targeted dual observer as the steering reference.** The selected 5 Hz model reduced computation and the average low-progress endpoint error. It missed the 2 mm ordinary-drive allowance by 8.56 mm. The full trajectory error rose even on the primary group. All results below concern five seconds of simulation with an assumed flat ground plane.

## Independent comparison

Use horizontal distances in mm. The two rough groups each contain 256 new physical motions, each viewed with four uninterrupted appearances. Average over those appearances per motion before computing the mean, percentile and paired 95% bootstrap interval. Worst is the largest error on any individual appearance. Path averages the 50 successive position errors. Differences are selected minus targeted. A positive difference favors the original model.

| Group | Mean, 10 Hz → 5 Hz | Difference interval | 95th, 10 Hz → 5 Hz | Path, 10 Hz → 5 Hz | Worst, 10 Hz → 5 Hz |
| --- | ---: | ---: | ---: | ---: | ---: |
| Low progress | 33.31 → 29.34 | −8.184 to −0.023 | 73.57 → 60.15 | 18.27 → 24.62 | 922 → 311 |
| Uniform | 29.74 → 32.08 | −1.28 to 5.68 | 79.29 → 75.20 | 16.29 → 20.65 | 847 → 210 |
| Ordinary, 512 | 8.86 → 19.41 | 9.19 to 12.00 | 19.49 → 50.71 | 5.36 → 11.84 | 102 → 113 |

The primary interval barely excludes zero. Only 122 of 256 low-progress motions improved. A few large corrections drive the mean. Of 1,024 views, errors above 80 mm fell from 79 to 34, removing 71 and introducing 26. Errors above 200 mm fell from 16 to two, both new. In the uniform group the counts went from 80 to 50 and seven to one respectively. Ordinary cases over 80 mm increased from one to five. All comparisons retain every view.

| Matched condition | Low progress, mean | Uniform, mean | Low progress, 95th | Uniform, 95th |
| --- | ---: | ---: | ---: | ---: |
| Nominal | 11.85 → 22.89 | 10.43 → 26.37 | 23.04 → 47.98 | 20.04 → 61.74 |
| Stripes | 68.08 → 30.58 | 50.51 → 33.46 | 204.29 → 65.00 | 119.58 → 83.48 |
| Weak texture | 19.39 → 26.29 | 21.36 → 31.00 | 41.09 → 58.75 | 56.66 → 78.69 |
| Blur and misregistration | 33.90 → 37.61 | 36.64 → 37.47 | 91.27 → 91.63 | 126.48 → 87.35 |
| Outage, evaluated separately | 108.42 → 40.87 | 44.28 → 30.04 | 394.18 → 102.88 | 104.86 → 72.04 |
| Mount 50 mm higher, 128 per group | 16.79 → 68.50 | 15.78 → 105.17 | 34.03 → 124.81 | 27.41 → 169.85 |
| No images, 128 per group | 560.99 → 560.99 | 121.21 → 121.21 | 1,270.88 → 1,270.88 | 194.71 → 194.71 |

The outage rows are errors at the end of the drive, after an opportunity to recover. They say little about steering inside the gap. All 6,400 scheduled post-launch camera slots in each uninterrupted low-progress view produced an edge. In the outage view, 5,376 were delivered and all produced an edge. The 10 Hz targeted reader had 10,496 supported ground intervals and 10,491 supported stereo intervals of 12,800 in that view. More accepted measurements by themselves do not ensure an accurate position.

## What mattered

Mean endpoint distances in mm. The constant gain search tied its corresponding fixed rules. The comparison changes the image schedule, visual estimator and fusion rule together.

| Method | Low progress | Uniform | Ordinary | Low progress with outage |
| --- | ---: | ---: | ---: | ---: |
| Commands and gyro | 572.61 | 108.30 | 31.06 | 572.61 |
| Fixed short | 85.40 | 60.36 | 23.02 | 32.87 |
| Fixed sparse | 71.04 | 50.40 | 24.63 | 27.27 |
| Fixed frequent | 61.80 | 49.69 | 24.63 | 27.15 |
| No memory, frequent | 32.19 | 37.94 | 19.29 | 49.06 |
| Recurrent short | 41.99 | 45.59 | 19.14 | 71.54 |
| Recurrent sparse | 33.84 | 38.64 | 19.22 | 45.77 |
| Recurrent frequent | 30.71 | 35.30 | 19.50 | 49.45 |
| Recurrent short with residual | 38.81 | 41.88 | 19.88 | 51.44 |
| Recurrent sparse with residual | 31.60 | 36.48 | 18.94 | 41.82 |
| **Recurrent frequent with residual** | **29.34** | **32.08** | 19.41 | 40.87 |
| Stereo at 10 Hz | 109.41 | 46.67 | 9.91 | 109.74 |
| Targeted dual at 10 Hz | 33.31 | 29.74 | **8.86** | 108.42 |

The fixed long comparison after an outage outperformed every fitted 5 Hz variant on low progress with that outage. Recurrent fitting contributed on uninterrupted drives. For ordinary driving every low-rate version fell short, suggesting a measurement precision problem before fusion.

## Diagnostic radii

[Calibration rule](DIAGNOSTIC.md). The fixed 112.25 mm radius covered all four appearances together on 249/256 low-progress and 247/256 uniform motions. The scaled radius covered 253/256 in both groups, with median radii of 100 and 109 mm. Across their 2,048 views, 252 scaled radii were at most 80 mm, with zero actual errors above 80 mm among those. The corresponding count on ordinary drives was 347/512, again with zero errors over 80 mm in that subset.

Raising the mount broke this pattern. Scaled radii covered only 93/128 low-progress and 51/128 uniform drives. Of 71 apparently narrow results, seven were wrong by more than 80 mm. None tripped a support flag. Total camera loss gave only 31/128 and 117/128 covered. Neither a returned image nor a low predicted error can waive a mount check or authorize a maneuver.

## Cost on a shared development laptop

Measured from images in memory, including initialization and all updates on 96 paired drives. CPU work from other experiments was concurrent. Times are elapsed ms. A ratio above one favors the lower-rate reader.

| Pass | Median 10 Hz total | Median 5 Hz total | Median paired ratio | 5 Hz faster | 10 Hz maximum delivered | 5 Hz maximum delivered |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| First | 1,766.08 | 722.50 | 2.354 | 95/96 | 136.59 | 106.66 |
| Second | 1,308.33 | 539.11 | 2.435 | 96/96 | 87.57 | 77.11 |

5 Hz image updates took 60.73 and 44.83 ms at the 95th percentile. Between images, maxima were 34.62 and 42.31 ms. On scheduled losses, maxima were 29.79 and 18.04 ms. The first run had two 5 Hz and four 10 Hz delivered updates reaching 100 ms. The second had none. Lower total cost passed the stated criterion. Neither observer belongs on a 20 ms command loop. Measure camera age, processor load and missed control deadlines on the target before use.

## Repetition

The 3,584 replays contain 1,024 distinct test drives and 179,200 position outputs. The independent streaming reader agreed with the batched computation within 4.45 × 10⁻¹⁶ in pose components. Mixture weights and shifts were identical. The reader used 81,152 updates with camera constraints, 8,448 missing slots and 89,600 intervening steps. Repeating the full scoring pass reproduced report SHA-256 `9bf0983c363518bd86b8137eb9a2f739243bc4a3fae469e8adf9030e8f083a21`. The exported passive model is pinned separately. Run the recorded-input check before transferring to another build.
