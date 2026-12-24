# Better outlines prevented strikes, mostly by declining to drive

[Protocol](PROTOCOL.md) · [Contact diagnosis](IMPACT.md) · [Reproduction](README.md) · [Acceleration and numerical checks](../../tools/survey_native/RESULTS.md) · [Starting from two grayscale images](../stereo_height/README.md)

**Keep the tuned geometry as the driving reference.** The learned one-frame detector raised obstacle overlap from 58.54% to 80.77%. The primary arrival improvement on combined roads remained inconclusive. Several trajectories hit geometry despite positive planned clearance. All data below are simulated.

## From one disparity image to terrain

The context model with two extra ray tests won on development at epoch 18 and an 80% score cutoff. The measured-only context control used epoch 20 and 75%. The local network used epoch 18 and 75%. Among 216 conventional rules, the development search chose median height at 82 mm, four supporting cells and hole filling. None of the cutoffs represents a calibrated probability of collision.

Each row covers all 2,048 ordinary test layouts, including 1,298 with a positive cell. Coverage is measured, while the predictions may extend into cells without measurements. The five-frame reference has more input and a different coverage mask.

| Method | IoU % | Recall % | Precision % | Edge recall % | Recall beyond 2 m % | Positive height MAE, mm | Missed regions / 1,646 | False alarms / 750 negative scenes |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| Original | 42.89 | 46.01 | 86.36 | 40.58 | 18.47 | 61.59 | 364 | 7 |
| Tuned | 58.54 | 72.08 | 75.70 | 63.99 | 58.79 | 43.01 | 152 | 48 |
| Measured context | 79.53 | 88.72 | 88.48 | 80.59 | 85.46 | 9.13 | 48 | 40 |
| Ray context | 80.77 | 89.40 | 89.33 | 81.63 | 87.28 | 8.44 | 47 | 34 |
| Local | 76.09 | 87.36 | 85.50 | 79.15 | 83.56 | 13.41 | 28 | 78 |
| Five-frame context | 83.13 | 91.55 | 90.04 | 84.95 | 89.79 | 6.70 | 27 | 25 |

The ray model's primary gain over tuned geometry was **22.23 percentage points** (paired 95% interval 21.18 to 23.28). Adding the two ray features to measured context contributed 1.24 points (0.78 to 1.68). It trailed the five-frame model by 2.36 points (1.67 to 3.07). The local network missed fewer whole regions while raising 44 more false alarms than ray context. Model choice depends on the downstream cost.

| Layout | Original | Tuned | Measured | Ray context | Local | Five frames | Scenes without a plane, one / five |
|---|---:|---:|---:|---:|---:|---:|---:|
| Ordinary, 2,048 | 42.89 | 58.54 | 79.53 | 80.77 | 76.09 | 83.13 | 1 / 0 |
| Oblique, 1,024 | 40.91 | 58.71 | 75.64 | 76.96 | 74.96 | 79.29 | 0 / 0 |
| Corrupted, 1,024 | 6.92 | 14.79 | 33.60 | 35.35 | 31.01 | 57.60 | 381 / 4 |

The table shows IoU percentages. Corruption exposed the one-frame limit. Even with the best one-frame score, ray context missed 379 of 819 positive regions. A new observation can help, but rest, temporal alignment and unchanged geometry must be established before combining images.

## From outlines to outcomes

Each condition uses the same initial measurement, steering controller and independently reconstructed terminal and strike checks. Refusals count in the denominator. Each row contains **arrivals / strikes / declined starts**. A drive may also miss its goal without either refusing the start or making contact.

| Roads | Original | Tuned | Ray context |
|---|---:|---:|---:|
| Ordinary, 192 | 185 / 0 / 3 | 183 / 0 / 7 | 182 / 0 / 6 |
| Combined, 256 | 146 / 26 / 4 | 140 / 11 / 39 | 149 / 4 / 53 |
| Changed, 128 | 62 / 10 / 8 | 60 / 5 / 19 | 69 / 0 / 28 |

On combined roads, versus tuned geometry, the learned method changed 168 paths, gained 19 arrivals and lost ten. The change was **+3.52 points** (−0.78 to +7.42). It added zero strikes and avoided seven, a change of −2.73 points (−4.69 to −0.78). Six avoided strikes were refusals. Only road 20 became a contact-free arrival. Relative to the original method it avoided 23 strikes and added one. Of the 23 avoidances, 17 stayed parked, four arrived and two moved without reaching the goal.

On ordinary roads the learned arrival change from tuned geometry was −0.52 points (−3.12 to +1.56). On changed roads it was +7.03 points (+0.78 to +13.28). Three of the five prevented strikes there were refusals. These secondary results do not settle the primary comparison.

### Review these combined roads first

* **0.** The original contour chose a path with positive lateral offsets and failed the endpoint without a strike. Both other contours chose the opposite side. The learned planner reported 54.7 mm clearance. The rear-left suspension arm hit at 5.140 s.
* **20.** Both geometry methods chose the same offsets and hit the front-left arm at 4.110 s. Ray context changed the offsets, reported a smaller nominal gap and arrived without contact.
* **85, 154 and 168.** Every method hit a non-tire component. The learned routes predicted gaps of 54, 51 and 104 mm. All three had substantial tracking errors. These cases motivate measuring where the executed footprint diverged from the planned one before attributing the failure to the detector.

All 1,728 departures were generated twice. The replay rechecked 55,764 motion decisions and their forecasts across the three methods, along with observed inputs, masks, paths and contact samples. Both scoring runs reproduced SHA-256 `e33a6ee967d7b327a09812f81cadc06187d6172ed4c3fdf354628817eef20394`. The image comparison reproduced `8b14ba7eee31c8fbc20dad551b64728fe185f5dac3ee07d79099d15753aa7c9b`. All three fits repeated with identical artifacts. These intervals reflect scene draws for fixed learned weights and exclude hardware variation.
