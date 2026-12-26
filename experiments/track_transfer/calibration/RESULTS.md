# A better forecast of error still missed the target

[Review](README.md) · [Design written after seeing the original scores](PROTOCOL.md) · [Original experiment](../RESULTS.md) · [Data source](https://github.com/norlab-ulaval/MTM-Pro/tree/b709295634da3042bb555bcdfa307724943407b3/data)

**Retrospective on one vehicle.** Updating a conditional quantile from completed drives reduced the number of two-second predictions that missed by more than 100 mm beyond the reported radius from **70 to 27** on gravel and **41 to 13** on grass, compared with the original disagreement radius. It gave the lowest average quantile loss on both surfaces. The mean gravel circle grew from 137 to 203 mm. Actual coverage reached **84.7%** on gravel and **88.3%** on grass. The comparison required 87–93% on both. Keep this as a diagnostic. No estimator has been qualified to set obstacle margins.

These measurements use the frozen [motion predictor](../selection.json). An update changes the circle around the forecast, never the path or the error. The earlier [17.1 mm mean endpoint gain](../RESULTS.md) against a physical model is a different result.

## All proposals, measurements reported 500 ms after the endpoint

Distances in millimetres. Excess averages the positive part of distance beyond the issued circle over *all* starts. Large counts errors more than 100 mm beyond the circle. Loss is the asymmetric 90% score defined in [the protocol](PROTOCOL.md). Lower is better. The simplest tracking method increased the radius by 45 mm after a miss and reduced it by 5 mm after a hit. It had better gravel coverage but larger loss and radius. All methods use the same starts.

| Site | Estimator | Coverage | Mean radius | p95 radius | Excess | Large | Loss |
|---|---|---:|---:|---:|---:|---:|---:|
| Gravel | Fixed | 63.3% | 118.5 | 118.5 | 30.09 | 86 | 30.70 |
| | Disagreement | 69.3% | 137.1 | 222.7 | 24.27 | 70 | 26.74 |
| | Miss tracking | 87.2% | 241.1 | 393.5 | 10.38 | 27 | 23.24 |
| | Rolling errors | 83.1% | 200.7 | 328.9 | 13.12 | 34 | 21.94 |
| | Rolling disagreement ratio | 83.1% | 213.9 | 402.0 | 11.70 | 29 | 21.84 |
| | Conditional | 75.6% | 144.9 | 227.0 | 18.43 | 45 | 21.68 |
| | Conditional, rolling ratio | **84.7%** | 203.0 | 400.3 | 10.61 | 27 | **19.66** |
| Grass | Fixed | 72.2% | 118.5 | 118.5 | 24.70 | 41 | 26.92 |
| | Disagreement | 76.1% | 130.3 | 195.7 | 21.19 | 41 | 24.58 |
| | Miss tracking | 87.4% | 234.1 | 453.5 | 9.71 | 17 | 23.49 |
| | Rolling errors | 86.8% | 189.3 | 382.1 | 11.28 | 21 | 20.58 |
| | Rolling disagreement ratio | 87.4% | 191.0 | 382.5 | 9.04 | 19 | 18.50 |
| | Conditional | 75.0% | 124.8 | 203.0 | 17.65 | 32 | 20.50 |
| | Conditional, rolling ratio | **88.3%** | 172.5 | 356.4 | 6.71 | 13 | **14.32** |

The worst individual file with the primary estimator covered 7 of 12 starts on gravel and 161 of 191 on grass. That short gravel file has substantial sampling noise. A different gravel file covered just 105 of 127.

## Uncertainty in the improvement

Each cell shows the loss reduction in mm for the conditional rolling estimate, a paired 95% interval over recording files, and the number of files improved. The intervals retain overlap within files. Different files still share terrain, weather, vehicle and a recording campaign.

| Compared with | Gravel, 12 files | Grass, 5 files |
|---|---|---|
| Original disagreement | 7.07 (2.69 to 10.92), 9 | 10.26 (−2.05 to 23.92), 3 |
| Rolling errors | 2.28 (−0.28 to 4.57), 7 | 6.26 (−0.37 to 11.93), 4 |
| Rolling disagreement | 2.18 (0.49 to 3.74), 8 | 4.18 (−2.06 to 9.92), 3 |
| Conditional alone | 2.02 (−0.37 to 4.02), 6 | 6.18 (−1.75 to 14.88), 2 |

## Where it still misses

These subsets overlap. Cold and late use different sections of each drive. Their difficulty differs, so subtracting the rows cannot isolate the feedback effect.

| Condition | Gravel starts | Coverage | Large | Grass starts | Coverage | Large |
|---|---:|---:|---:|---:|---:|---:|
| No earlier report yet | 67 | 89.6% | 1 | 28 | 89.3% | 0 |
| 16 or more earlier reports | 503 | 86.7% | 14 | 436 | 87.6% | 12 |
| Changing demand | 231 | 83.1% | 10 | 176 | 88.1% | 2 |
| Steady demand | 489 | 85.5% | 17 | 363 | 88.4% | 11 |

Each cell below gives coverage and loss. Delay is **additional** to the measured two seconds. A sparse feed returns every fourth endpoint starting with the first in each file. The yaw-rate fault silently freezes the historical signal while leaving the position reference available. These are simulated faults on recorded data.

| Reporting | Gravel | Frozen yaw | Grass | Frozen yaw |
|---|---|---|---|---|
| 0.5 s | 84.7%, 19.66 | 84.0%, 20.81 | 88.3%, 14.32 | 87.6%, 16.01 |
| 2.5 s | 83.9%, 20.22 | 83.3%, 20.69 | 87.4%, 14.06 | 87.4%, 15.21 |
| Sparse 0.5 s | 82.6%, 19.87 | 83.5%, 20.37 | 86.3%, 14.37 | 89.6%, 16.17 |
| Sparse 2.5 s | 82.2%, 20.17 | 83.1%, 20.31 | 85.9%, 14.45 | 89.2%, 16.06 |
| No feedback | 75.6%, 21.68 | 70.1%, 24.53 | 75.0%, 20.50 | 71.8%, 22.90 |

The small changes in some cells do not imply a benefit from delaying, losing or corrupting data. Endpoint reports are observations of *one recorded execution*. If a robot considers several proposals, it cannot use measured feedback for a proposal it did not execute.

## Verification

The two evaluation runs agreed byte for byte, including the local records of every issued radius and label count. Across two sites, two input conditions, five delivery schedules and seven methods, direct recomputation agreed with **88,130** issue-time estimates. The baseline trajectory audit passed again. The [method](README.md) requires measured clocks and the original comparison hashes.

Replay SHA-256 `114ddaf937c0baf7e9f4f4e09fe27d176f547f9c5e91223ce6d401c1f051a56d`.
