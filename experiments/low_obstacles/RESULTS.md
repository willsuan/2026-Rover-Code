# A simpler height check kept more useful grasps

[Registered comparisons](PROTOCOL.md) · [Reproduction](README.md) · [Prior decisions](../grasp_revisit/RESULTS.md) · [Search after a veto](../grip_search/README.md)

**Choose the height check as the baseline for further simulation.** It blocked all 46 pad collisions in the previous 576-trial challenge, but withheld 91 previously verified transfers. The learned check blocked the same collisions and lost 140 verified transfers. These are conditional results from stationary simulated tables. Smaller obstacles and later contact by the load remain credible failure modes.

## Independent perception test

Training on 3,072 fixtures and selecting on 384 separate development fixtures favored the model with an explicit distance from the measured tool axis. Development intersection over union rose from 77.67% to 89.63%. On the 768-scene test, the selected model achieved **89.37%** intersection over union in registered windows, with 40,729 correctly marked cells among 45,574 in the union. The classifier's segmentation score alone would overstate its value to a grasp planner.

Calibrate on 384 separate empty fixtures, using maxima across the observed probes. The cutoffs were 4.40559 for height evidence and −3.74422 for the largest occupancy logit. These different scales cannot be compared as probabilities. Of 1,536 test windows, 1,442 registered. Of 13,824 candidate probes, 846 lacked support. All 5,582 initially cleared probes had comparison evidence. Of these, 117 overlapped a reference pad volume in just 21 different fixtures.

| Added veto | Missed among 117 overlaps | Incorrect veto among 5,465 clear | Fixtures with incorrect veto |
| --- | ---: | ---: | ---: |
| Height | 0 | 114 | 73 |
| Convolutional occupancy | 0 | 144 | 103 |
| Either | 0 | 174 | 116 |

The primary difference in missed overlaps was zero on these fixtures. A zero-width bootstrap interval here reflects no observed disagreements on only 21 affected scenes. It cannot establish equivalence or a physical miss rate. The network incorrectly vetoed an additional 0.55 percentage points of previously clear probes, with a paired 95% interval of +0.02 to +1.03 points.

## Mechanical consequences of holding or substituting the grasp

All methods used the same stored exposures and completed physics as the original adaptive comparison. A substitute was eligible only when the coarser search had independently produced an acceptable decision using the same observation window. Column pairs give verified deliveries followed by grip losses.

| Policy | Standard / 2,160 | Low and thin / 576 | Contacts on low and thin |
| --- | ---: | ---: | ---: |
| Adaptive | 1,530 / 7 | 412 / 11 | 46 |
| Height | 1,410 / 7 | 321 / 9 | 0 |
| Height with substitute | 1,437 / 9 | 343 / 14 | 0 |
| Network | 1,389 / 4 | 272 / 6 | 0 |
| Network with substitute | 1,431 / 6 | 307 / 15 | 0 |
| Either | 1,368 / 4 | 272 / 6 | 0 |
| Either with substitute | 1,410 / 6 | 307 / 15 | 0 |

In that stress comparison, the height veto reduced contacts per attempted scene by 7.99 percentage points (95% paired interval 5.90 to 10.24 fewer). It reduced successful deliveries by 15.80 points (12.85 to 18.92 fewer). The extra substitute regained 22 deliveries at the cost of five additional lost grips. No standard policy touched a block in the original 2,160 cases. None proposed a motion on 2,304 negative tools. A filter that only withholds prior actions has no way to correct missed detections of the target.

The original training fits, synthetic observation archives, calibration and both analyses were independently reproduced in the original local environment. The result records identify the model, source, and all tested groups. The three files are `low-threshold.json` (`11a28ec98ad5`), `low-results.json` (`86729e9e46ed`) and `low-transfer.json` (`2e80625f70c4`). These are SHA-256 prefixes.
