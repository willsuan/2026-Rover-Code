# What happened when the rover steered from its own estimate

[Protocol](PROTOCOL.md) · [Reproduce](README.md) · [Nine action replays](failures.json)

All 26,624 drives use simulated surfaces, a placeholder vehicle, synchronized instruments and the same fixed destination within a course. A success requires settling, final planar position within 80 mm, heading within 0.08 rad and no non-tire impact over 1 N. The denominator includes declined departures. The tables show **successes / drives with a strike**. The noisy pose comparator receives an independent measurement of ground truth every 200 ms.

## Rolling predictor and five-frame survey

| Position input | Ordinary · 384 | Lag · 256 | Steps · 256 | Combined · 512 | Changed · 256 |
|---|---:|---:|---:|---:|---:|
| Noisy pose | 353 / 0 | 240 / 0 | 185 / 3 | 374 / 2 | 177 / 6 |
| Nominal response | 32 / 0 | 4 / 0 | 36 / 7 | 15 / 13 | 5 / 7 |
| Learned commands and gyro | 238 / 0 | 119 / 0 | 142 / 0 | 117 / 3 | 68 / 5 |
| Learned rear pair | 267 / 0 | 183 / 0 | 155 / 1 | 290 / 3 | 136 / 4 |
| Learned four | 343 / 0 | 227 / 0 | 180 / 1 | 356 / 3 | 165 / 4 |
| Mean of six | 114 / 0 | 80 / 0 | 160 / 3 | 224 / 2 | 115 / 4 |
| Median of six | 124 / 0 | 84 / 0 | 167 / 2 | 286 / 2 | 132 / 4 |
| Learned six | 342 / 0 | 228 / 0 | 181 / 0 | **357 / 3** | 165 / 4 |
| Declined, each row | 9 | 6 | 66 | 133 | 59 |

**Primary result.** Compared with the six-wheel mean, the learned six-wheel model gained 137 successes and lost four on the same 512 combined requests. That is +25.98 percentage points, with a paired 95% bootstrap interval of +22.07 to +29.89 points. All arms departed on the same 379 requests. Of those, the learned model ended with a median error of 32.2 mm and a 95th percentile of 84.5 mm. Its worst endpoint missed by 2.22 m. The survey and predictor still require six measured wheels even when a different subset updates the pose.

**The additional strike matters.** The count increased from two to three. A bootstrap on a small number of events cannot establish safety. Three targeted replays separate two error sources.

* Course 87 hit the middle left suspension at 5,288 ms using the mean. The learned model hit the rear left at 6,070 ms. The external pose arm cleared both.
* Course 179 added a front left impact at 4,904 ms in the learned arm, with a 74 N peak. Both the mean and the external pose arm cleared it.
* On course 417 every estimator hit the middle right suspension. The first strike in the learned arm occurred at 4,182 ms. Three intervals contained forces over the threshold, with a 153 N peak. None was visible at the 20 ms sampling instants. Revisiting the route and the contact measurement is necessary even with an external pose source.

## Single depth image and fixed feedback law

| Position input | Ordinary · 384 | Lag · 256 | Steps · 256 | Combined · 512 | Changed · 256 |
|---|---:|---:|---:|---:|---:|
| Noisy pose | 357 / 0 | 137 / 0 | 191 / 9 | 91 / 69 | 54 / 30 |
| Nominal response | 41 / 0 | 22 / 0 | 47 / 14 | 56 / 56 | 24 / 24 |
| Learned commands and gyro | 248 / 0 | 44 / 0 | 146 / 9 | **21 / 54** | 16 / 29 |
| Learned rear pair | 276 / 0 | 102 / 0 | 155 / 10 | 82 / 63 | 54 / 27 |
| Learned four | 344 / 0 | 134 / 0 | 191 / 8 | 94 / 62 | 64 / 28 |
| Mean of six | 137 / 0 | 67 / 0 | 176 / 8 | 165 / 55 | 85 / 24 |
| Median of six | 145 / 0 | 81 / 0 | 182 / 9 | 154 / 54 | 89 / 25 |
| Learned six | 346 / 0 | 134 / 0 | 191 / 8 | 94 / 62 | 62 / 27 |
| Declined, each row | 6 | 3 | 43 | 13 | 11 |

Here the command variants really can run with no wheel measurements. The learned variant gained 228 ordinary successes and lost 21 relative to the nominal response. On combined courses it gained 20 and lost 55, a **6.84 point decrease** with a paired interval from −10.16 to −3.71 points. Even supplying external position achieved only 91 successes there. The two families choose different routes and reject different requests. Compare the effect of changing an observer only within its own family.

### Exploratory check on run-on

On the subset of combined courses with no hold or strike, the table shows signed world x errors in millimeters. The first column after the count is what the controller believed minus actual x at its last decision. The next columns use the original goal. Each median is computed separately.

| Observer | Clear drives | Belief error | Start of coast | Final | Final x over goal by >80 mm |
|---|---:|---:|---:|---:|---:|
| Nominal response | 443 | +187 | −172 | −129 | 3 |
| Learned commands | 445 | −359 | +244 | +320 | 363 |
| Mean of six | 444 | +49 | +25 | +20 | 76 |
| Learned six | 437 | −13 | +109 | +94 | 246 |
| Noisy pose | 430 | 0 | +114 | +74 | 201 |

Two errors can cancel. The wheel mean overestimates distance in this subset while the fixed controller tends to stop long even with accurate position. That explains why selecting a position estimator by clear arrivals alone risks keeping a biased sensor model. The next comparisons should measure independent optical translation, delayed actuator response and the actual steering outcome separately.

## Reproduction keys

Score `64b7cdc1c493ff346c54095e53c30ec89e4611716bcd8cda93379aa3969b152d`. Overrun audit `0bf501906ad2be11859795e552b1071fd6b162dfc71217b5a41c4d2919724a89`. Contact inputs `58168f531da603737e497a9a08c80576e229f7c18c76fcf4ae492bbb7b4bd80f`. Each score and diagnostic was regenerated from the archived observations, and all nine action logs matched the recorded forces and poses.

A separate full replay regenerated the contact simulations, departure surveys, sensor estimates and applied plan histories for all 26,624 drives in both families. Every group and manifest matched exactly on the same build. That validates reproducibility conditional on this fixture, code and library environment. Timing was excluded.
