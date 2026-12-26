# Frozen geometry comparison

[Protocol](PROTOCOL.md) · [Detector and camera definitions](README.md)

**Primary comparison.** Correct both optical rays after matching against the same adaptive camera without the shift. This is the clean test of a bearing offset. It neither redetects points nor changes the selected disparities. Retain the alternative patch sampling locations, precise detector and sign reversal on all views of 12 and 20. All remain diagnostics. Even a large gain with the opposite sign would leave the physical interpretation unresolved.

## Development before the new replays

The single-image symmetry test measured all 24 images per section at each resolution. Across 22, 08 and 21 the 5/8 test retained 40,648 distinct matches with the stock detector. On all three sections, the median offset was **+0.400002 and +0.400003 pixels** horizontally and vertically. For comparison, precise upsampling measured offsets within 0.000006 pixels of zero, and the full-resolution stock offset was exactly +0.25 pixels to six decimal places. Those decimals describe a numerical convention. Physical feature locations have much greater uncertainty.

At full scale and at reductions of 1/2, 5/8, 3/4 and 7/8, the section medians followed 0.25 divided by the detection ratio. Section 22 gave the following measurements in original pixels.

| Detector scale | Predicted stock | Observed horizontal | Observed vertical |
|---:|---:|---:|---:|
| 1/2 | 0.500000 | 0.500000 | 0.500000 |
| 5/8 | 0.400000 | 0.400002 | 0.400003 |
| 3/4 | 0.333333 | 0.333342 | 0.333340 |
| 7/8 | 0.285714 | 0.285728 | 0.285722 |
| 1 | 0.250000 | 0.250000 | 0.250000 |

### The direction of the motion change is surprising

On the original 22 stream all 432 intervals were accepted. Correcting the two rays increased horizontal RMS error by almost 16%. The opposite sign decreased it by 15%. Even a physically motivated symmetry adjustment can disturb a cancellation between errors elsewhere in a pipeline. Sampling at the adjusted location caused a much larger change in distance. These observations concern this camera and sequence.

| Variant on 22 | 10 m median / p95 mm | 10 m bearing p95 ° | Horizontal RMS / last m |
|---|---:|---:|---:|
| Stock | 56.3 / 112.8 | 0.524 | 0.5165 / 0.7910 |
| Rays | 59.1 / 115.1 | 0.589 | 0.5973 / 0.9205 |
| Patch | 80.6 / 135.6 | 0.578 | 0.7106 / 1.0649 |
| Precise | 84.6 / 147.5 | 0.813 | 0.8503 / 1.3611 |
| Horizontal only | 56.3 / 112.3 | 0.580 | 0.5789 / 0.8933 |
| Vertical only | 58.9 / 115.7 | 0.531 | 0.5354 / 0.8189 |
| Opposite | 53.6 / 109.9 | 0.461 | 0.4391 / 0.6648 |
| Half | 57.6 / 114.0 | 0.554 | 0.5563 / 0.8547 |
| 1.5 times | 60.4 / 115.8 | 0.624 | 0.6389 / 0.9871 |

The original 08 and 21 recordings contain three lost intervals each. A clock gap leaves 08 with too little uninterrupted launch travel to score absolute 10 m bearing and 21 with no launch motion. All five cameras preserved the same counts of connected 10 m windows on these two sections. Median errors increased from 52.45 to 55.08 mm on 08 and 57.73 to 60.27 mm on 21 with the ray correction. On 22 the horizontal RMS also rose in each artificial condition. The table gives successes within 100 mm out of the same 349 potential 10 m windows.

| View on 22 | Stock | Rays | Patch | Precise | Opposite |
|---|---:|---:|---:|---:|---:|
| Recorded | 313 | 311 | 248 | 230 | 318 |
| Shared glare | 282 | 275 | 195 | 203 | 286 |
| Unequal | 292 | 281 | 214 | 198 | 295 |
| Veil | 318 | 315 | 270 | 226 | 322 |

Patch lost an interval in glare after 235 accepted launch intervals. Precise lost one in veil after 166. Each could then connect just 320 of 349 windows. Opposite preserved coverage but added one step-length error above 200 mm in veil. No development method added a step error above 1 m.

## Frozen distance diagnostic

Use an independent scalar for each of the five main methods, fit only on original recordings from 22, 08 and 21. The [existing median rule](../trails/measure.py) first computes the median surveyed to estimated 10 m chord ratio within each section, then the median of those three estimates. The selected scales are below. They affect only secondary distance and path reports. Bearings are invariant to a common positive rescaling where support is unchanged.

| Method | 22 | 08 | 21 | Multiplier |
|---|---:|---:|---:|---:|
| Stock | 0.994491 | 0.994860 | 0.994324 | 0.9944908845210132 |
| Rays | 0.994248 | 0.994607 | 0.994070 | 0.9942480661996251 |
| Patch | 0.992106 | 0.992509 | 0.992246 | 0.9922461002308581 |
| Precise | 0.991809 | 0.992310 | 0.991978 | 0.991978120509964 |
| Opposite | 0.994729 | 0.995092 | 0.994577 | 0.9947287779972611 |

Do not use any pilot, sign, sampling or scale result to change the primary gate. The evaluation compares each candidate separately to Stock. Use their shared launch prefix and jointly supported windows for paired direction, bend and chord changes. Count disconnected windows as failures in the overall success fraction. A lost interval disqualifies the primary. Evaluation on already studied routes 12 and 20 is retrospective.

| Frozen file | SHA-256 on this build |
|---|---|
| Detector symmetry, repeated | `0201db1e4fe3071415d8e3daeb2c022f54847e201b5b85ab220d5adbf072bc67` |
| Development camera split | `1a1bc4f720258f97357b8b781e3fe3b967d1cff418476268e41f6a5e7f8c2c01` |
| Development report, repeated | `a2188be4e0ecf02790e750f249dc980dae3b3397234e4947972d328e6d54b90e` |
