# Additional stationary measurements recover most of the gain

[Design](PROTOCOL.md) · [Run the comparison](README.md) · [Follow-up on shallow blocks](../low_obstacles/README.md)

On the six original layouts, adaptive inspection completed **1,530 of 2,160** transfers (70.83%). The five-frame reference completed 1,402 (64.91%). Comparing the same scenes, adaptive gained 128 deliveries and lost none. The difference is **+5.93 percentage points** with a 95% paired bootstrap interval of +4.91 to +6.94. These are rendered observations and simulated grasp, carry and release. Count each declined scene in the denominator. Every verified delivery requires a visible contact pixel and the independent release witness.

## Which part helped?

| Standard layouts | Proposed | Withheld | Verified | Grip losses | Workspace rejections | Contacts | Longer captures |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| Current | 1,415 | 745 | 1,402 | 10 | 3 | 0 | 0 |
| Fine | 1,423 | 737 | 1,419 | 3 | 1 | 0 | 0 |
| Longer | 1,532 | 628 | 1,512 | 15 | 5 | 0 | 311 |
| Adaptive | 1,539 | 621 | 1,530 | 7 | 2 | 0 | 305 |

Taking four more samples when the initial depth was incomplete accounted for most of the improvement. In 360 scenes with heavy loss of depth measurements, verified transfers rose from **13 to 130**. That is 117 of the 128 extra completions. None of the four approaches delivered between the opposing obstructions in the 360 pinch cases. Across all layouts, adaptive spent an additional 11.30 ms of simulated camera history per scene on average, entirely from 305 extra 80 ms waits. This does not include observation processing, transport or any arm movements.

The 95th percentile final error among verified deliveries was 17.53 mm for current and 17.89 mm for adaptive. Corresponding 95th percentiles of peak jaw force and roll load among trials with measurements were 10.10 N and 0.248 N·m for current and 10.10 N and 0.250 N·m for adaptive. The 9.2 N virtual setpoint did not cap the transient measured peak.

## Changes in obstacle size

| Method | Thin verified / 288 | Low verified / 288 | Total proposals | Grip losses | Contacts |
| --- | ---: | ---: | ---: | ---: | ---: |
| Current | 227 | 138 | 434 | 22 | 44 |
| Fine | 235 | 145 | 436 | 8 | 46 |
| Longer | 246 | 149 | 467 | 25 | 44 |
| Adaptive | 256 | 156 | 471 | 11 | 46 |

All 46 adaptive contacts involved the pads and the low blocks. The intermediate comparisons isolate two newly introduced strikes to the finer search. Both original transfers succeeded, and both failures occurred even with just the initial capture. In seed 45510095 the measured shift changed from −14.97 to −11.84 mm and the left pad struck at 1,160 ms. In seed 45510239 the change was only −29.10 to −28.29 mm and the right pad struck at 1,306 ms. Precision below a millimetre in a reported coordinate does not establish that much physical clearance.

Across 2,304 additional sets of images with 12 alternate tool labels no method selected a wrong tool, including selections before placement. The evaluator did not move negative objects. No contacts on the standard layouts and no false selections on this set do not establish safety on different objects or a physical rig.

**Decision.** Retain the short repeat as a candidate to test on recorded stationary bursts. The new contact failures disqualify an unconditional switch to finer search. Neither version justifies removing the low-block protection. The altered sizes defeat the original observer even without refinement.

The [paired scorer](score.py) uses 4,000 whole-scene resamples. Full inputs and ordering are recorded in the result. The independently recomputed result file `grasp-views.json` has SHA-256 `521dc060cf61e66247237d678968f7057dd8de47809aa5c1fed378c7e37be1c4`.
