# A few new contacts survived the original checks

Looking for another contact after an early veto recovered useful placements on this stationary synthetic bench. The simple first passing contact delivered more 5 mm hits than the extra perturbation requirement. No replacement added an observed incident here. Very few starts qualified, and earlier accepted grips still hit obstacles.

[Comparison design](PROTOCOL.md) · [Reader and replay](README.md) · [Deterministic checksums](SHA256SUMS)

## Every start counts

The table gives verified transfers, then verified placements within 5 mm and 10 mm. The 144 small-block starts also ran under fixed color interference. Keep those paired camera conditions separate. Each hold, incorrect object, physical refusal and failed transfer contributes zero hits.

| Selector | Matched 192 | Shifted 192 | Small blocks 144 | Same 144 with color interference |
| --- | ---: | ---: | ---: | ---: |
| Original | 130 / 118 / 122 | 154 / 148 / 149 | 65 / 55 / 59 | 67 / 60 / 63 |
| First passing | 134 / 122 / 126 | 155 / 149 / 150 | 72 / 62 / 66 | 67 / 60 / 63 |
| Ranked | 134 / 122 / 126 | 155 / 149 / 150 | 72 / 62 / 66 | 67 / 60 / 63 |
| All six perturbations | 133 / 121 / 125 | 155 / 149 / 150 | 69 / 59 / 63 | 67 / 60 / 63 |
| Also require a 5 mm margin | 132 / 120 / 124 | 155 / 149 / 150 | 69 / 59 / 63 | 67 / 60 / 63 |

The primary comparison, all six perturbations against original on matched starts, added **3/192** at 5 mm, or +1.56 percentage points [0.00, 3.65] under 4,000 paired start resamples. One came from a leverage refusal and two from a paired color veto. The shifted gain was 1/192, +0.52 [0.00, 1.56], from leverage. The small-block gain was 4/144, +2.78 [0.69, 5.56], split evenly across reasons. No replacement qualified under color interference. Its different original rate reflects changes before reconsideration.

- The original reader held 61 matched, 38 shifted, 78 small-block and 76 color-interference requests. The six-perturbation rule held 58, 37, 74 and 76 respectively. Every added attempt under that rule verified within 5 mm.
- All methods withheld all **72 non-targets**. There were no wrong-tool proposals, mechanical refusals, reported grip losses or other transfer failures beyond the contacts below.
- Matched start 41 hit a block with the right pad at 1,210 ms. Small-block start 44 hit one with the left pad at 1,744 ms under both camera conditions. These were earlier accepted commands and remained unchanged by every selector. They count as failures. This search cannot repair an unsafe command that already passed.
- The study simulated 138 distinct matched commands and 155 shifted commands. The paired small-block conditions used 142 distinct commands in total, including two different commands on start 44. The common scene and correlated alternatives count once per start for each method and condition.

## Where the candidates disappeared

| Evidence | Matched | Shifted | Small | Color interference |
| --- | ---: | ---: | ---: | ---: |
| Leverage and paired vetoes considered | 32 + 13 | 24 + 0 | 27 + 12 | 22 + 1 |
| Reacquired pixel returns | 1,185 | 705 | 967 | 575 |
| Rejected by raw approach | 770 | 257 | 457 | 290 |
| Rejected by height or appearance | 133 | 291 | 231 | 138 |
| Rejected by leverage | 104 | 86 | 98 | 43 |
| Admitted alternatives | 14 | 2 | 12 | 0 |
| Starts with any alternative | 4 | 1 | 7 | 0 |
| Starts with several | 3 | 1 | 3 | 0 |

These are sequential screening counts. The omitted filters include proximity to the earlier veto, support, paired appearance, bounds and contact patch evidence. Individual returns on the same handle are correlated.

Ranking changed the first choice on three matched starts and one small-block start. Mean terminal error among the added verified releases went from 1.763 to 1.657 mm matched and 1.497 to 1.224 mm small-block. Both methods had identical 5 mm outcomes. The six-perturbation rule rejected one successful matched replacement and three successful small-block replacements. The last accuracy margin rejected another genuine matched hit. For the six-perturbation releases the inherited forecast circle covered 2/3 matched, 1/1 shifted and 4/4 small-block endpoints. These counts are too small to establish coverage or risk.

## Compute cost

Median / 95th percentile wall milliseconds, one host thread, from decoded images to the camera decision. Each complete group uses the first 30 starts including holds, after warmup. Loading, acquisition and physics are excluded.

| Camera input | Original | Reconsideration enabled | Only starts reconsidered |
| --- | ---: | ---: | ---: |
| Matched | 214.6 / 298.3 | 229.6 / 786.1 | 637.0 / 878.2 on 8 |
| Shifted | 143.4 / 245.8 | 139.4 / 625.0 | 602.7 / 645.1 on 5 |
| Small | 229.5 / 294.2 | 288.8 / 694.6 | 628.1 / 730.1 on 13 |
| Color interference | 239.4 / 311.6 | 233.4 / 750.4 | 695.1 / 800.2 on 5 |

Median CPU times with reconsideration enabled were 217, 136, 274 and 228 ms. Among only reconsidered starts they rose to 615, 593, 602 and 677 ms. Host variation affects both paths. This extra computation is a plausible offline second opinion when the first grip is unavailable. For hardware review, keep the raw clearance evidence, diagnose the earlier contacts and measure whether a candidate survives actual pose error before granting any recovery authority.

## Replays

- Matched start 15 has a paired veto in the second view at pixel [84,90]. The robust choice at [87,94] is 18.07 mm away on the table. It passes all six probes and finishes 1.555 mm from the marker. The first passing alternative is 10.23 mm away and finishes 1.341 mm from the marker.
- Matched start 187 has a single replacement. A backward perturbation and a positive yaw perturbation fail. The first selector nevertheless verifies a 0.624 mm placement under nominal physics. The robust selector abstains.
- Matched start 4 retains the original leverage hold. None of 27 reacquired returns qualifies.
