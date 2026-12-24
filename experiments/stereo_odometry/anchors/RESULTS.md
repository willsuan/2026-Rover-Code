# Reducing position drift with delayed map fixes

[Reproduce](README.md) · [Method and decision rule](PROTOCOL.md) · [Frozen choice](SELECTION.md) · [Motion inside gaps](OUTAGE.md)

**Advance the heading-and-scale estimator to read-only comparisons on independently surveyed CU recordings.** The primary test passed the stated requirements on the reserved path and the exploratory cross-check. The result depends on a published starting orientation, recorded stereo and tilt, and artificial messages generated from part of the same survey used for scoring. It measures sensitivity to those conditions. It cannot establish receiver accuracy, an arrival tolerance or a bound on drift.

## Main comparison

For each route, compute errors at withheld camera times relative to the same sampled position source. Exclude every designated message slot and the launch. Within each noise realization calculate each statistic. Take the median across realizations of that one path. The last two columns show the worst observed value over all realizations. Units are horizontal metres. The local stereo stream remains unchanged.

| Route and estimator | Median | 95th | RMS | Final | Worst point | Largest map update |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| 12 latest translation | 0.595 | 2.104 | 1.115 | 5.075 | 5.268 | 2.627 |
| 12 short similarity fit | 0.149 | 0.326 | 0.184 | 0.402 | 0.582 | 0.545 |
| **12 recursive heading and scale** | **0.100** | **0.252** | **0.135** | **0.350** | 0.685 | 0.424 |
| 20 latest translation | 0.190 | 0.461 | 0.253 | 0.096 | 0.783 | 0.789 |
| 20 short similarity fit | 0.089 | 0.256 | 0.130 | 0.048 | 0.605 | 0.484 |
| 20 recursive heading and scale | 0.083 | 0.211 | 0.114 | 0.042 | 0.456 | 0.377 |
| 22 latest translation | 0.094 | 0.215 | 0.118 | 0.090 | 0.362 | 0.520 |
| 22 short similarity fit | 0.089 | 0.194 | 0.112 | 0.060 | 0.466 | 0.418 |
| 22 recursive heading and scale | 0.084 | 0.197 | 0.110 | 0.056 | 0.437 | 0.378 |

The 557.10 m path on section 12 has 2,766 stereo times, 45 designated positions and 2,720 scored positions. The last 36.16 s cover 25.96 m. In contrast, the last 34.62 s of section 20 and 38.69 s of section 22 cover only 39 and 38 mm. They primarily test a stationary endpoint. Section 20 has 1,443 times, 32 designated fixes and 1,410 score points. Section 22 has 433, 16 and 416. The ordinary position perturbation was 80 mm per axis with delays from 100 to 1,500 ms. The 48 realizations each on 12 and 20, and 16 on 22, reuse the same imagery within each section. The number of reserved independent routes is one.

## Stress cases on the reserved route

Each entry gives typical run 95th / final horizontal error in mm. A final loss applies in every condition. Each method is frozen before scoring this path.

| Map estimate | Ordinary | 350 mm noise | Central loss | 4 m jumps | 0.6 m bias | Late delivery |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| Local only | 48103 / 51291 | 48103 / 51291 | 48103 / 51291 | 48103 / 51291 | 48103 / 51291 | 48103 / 51291 |
| Latest translation | 2104 / 5075 | 2266 / 5109 | 6035 / 5075 | 4514 / 4979 | 1790 / 5065 | 3987 / 7310 |
| Smoothed translation | 2993 / 5933 | 3048 / 5950 | 6455 / 5933 | 3943 / 5399 | 2617 / 5910 | 4955 / 8088 |
| Short rigid fit | 351 / 486 | 682 / 539 | 1848 / 486 | 479 / 619 | 763 / 931 | 534 / 613 |
| Short similarity fit | 326 / 402 | 762 / 567 | 1848 / 402 | 452 / 550 | 678 / 764 | 524 / 545 |
| Recursive heading | 273 / 368 | 714 / 653 | 1425 / 368 | 351 / 493 | 770 / 868 | 394 / 472 |
| **Recursive heading and scale** | **252 / 350** | **680 / 456** | **1549 / 350** | **321 / 412** | **711 / 730** | **363 / 407** |

The heading-only model had a lower typical 95th during the central loss. The short similarity fit had a lower 95th under bias and a lower worst individual error in the ordinary test. The chosen method accepted all 2,160 ordinary messages. The jump test rejected 432 on innovation and used 1,728. The late test rejected 720 as expired and used 1,440. Only two innovations were rejected in the persistent bias case. A receiver can be consistently wrong, including when the reported measurement noise is small. Absolute confirmation needs an independent source.

## Just before the first position returns

Suppress the central 90 s of fixes. The actual time between arrivals is longer because of the message period and jitter. Compare at the last eligible point before the first new arrival. Distances are the arc traversed over withheld samples. The final two columns distinguish the ordinary stream and the loss on identical camera times.

| Path | Typical gap | Travel | Latest, with loss | Short similarity, with loss | Recursive, ordinary | Recursive, with loss |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| 12 | 106.23 s | 84.86 m | 8.468 m | 2.824 m | 0.095 m | 2.436 m |
| 20 | 105.70 s | 63.42 m | 2.868 m | 0.231 m | 0.099 m | 0.240 m |
| 22 | 106.11 s | 40.63 m | 0.329 m | 0.463 m | 0.063 m | 0.439 m |

On section 12, median recursive error at 10, 25 and 50 m into that part of the path was 0.237, 0.569 and 1.338 m. In ordinary delivery at those points it was 0.237, 0.238 and 0.144 m. The scale and heading estimates retain old mistakes through an outage. The ranking reversed on section 22. Report receiver age and avoid converting a map update into a velocity step.

The repeated full histories and scores matched. Section 12 decision SHA-256 `465aadee6e03b26e6f1023dec06fced2f28339efce6b379a2e4758c6c0c5d354`, report `ed300f8f1a8ad5b842f4989b12fbcd6059c868d463fe1a217c66bcdd81130b1c` and outage comparison `b0c9c40ca5fa51c794b643e05832053012b852941a1b8ec5b6c2868eebfae778`.
