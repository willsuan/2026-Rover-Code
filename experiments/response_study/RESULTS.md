# How much did the response model help?

**Simulation only.** The hybrid drove prediction error down when traction or actuator response changed. The earlier adaptive model remained the strongest on the reference condition. The choice of operating distribution matters more than the average ranking.

## Four conditions per command history

[Protocol](PROTOCOL.md) · [Code and reproduction](README.md) · [Closed-loop experiment](../corridor_study/PROTOCOL.md)

Of 34,816 simulated windows, 24,576 trained the models, 2,048 selected checkpoints and 8,192 measured performance. The last group consists of 2,048 fresh command histories repeated in each of four conditions. Equal weighting is an experimental choice. All terrain is flat. The newly trained models have already seen a range of grip and actuator conditions during fitting.

Mean errors below use millimetres and milliradians. The primary score is two-second position error plus 0.4 m per radian of absolute heading error. For each row, average across four conditions within each history, then calculate the mean and 95th percentile across histories. “Path” is mean position error over the first two seconds. “After zero” measures position error after another second with no demand. “Coast” compares only the displacement vectors in that final second.

| Model | Score | Score p95 | Position | Heading | Path | After zero | Coast |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| Instantaneous | 311.42 | 639.68 | 181.87 | 323.86 | 119.44 | 165.77 | 117.52 |
| Filter mixture | 77.02 | 166.74 | 55.97 | 52.62 | 37.05 | 58.34 | 35.17 |
| Frozen earlier | 69.57 | 138.70 | 53.32 | 40.62 | 32.58 | 59.67 | 30.67 |
| Refit earlier | 39.56 | 93.38 | 29.42 | 25.34 | 20.26 | 29.97 | 21.10 |
| Direct | 38.02 | 92.92 | 28.05 | 24.93 | 18.39 | 27.08 | 17.72 |
| Hybrid | **34.87** | **90.83** | **25.65** | **23.05** | **16.69** | **24.79** | **16.61** |

Paired difference in the primary score, hybrid minus comparator, in mm. The intervals use 4,000 paired bootstrap draws of command histories with all models fixed.

| Comparison | Difference | 95% interval |
| --- | ---: | ---: |
| Refit earlier | −4.68 | −5.24 to −4.12 |
| Direct | −3.15 | −3.62 to −2.69 |
| Filter mixture | −42.14 | −43.65 to −40.76 |
| Frozen earlier | −34.69 | −36.03 to −33.43 |

## The regressions

Mean score by condition in mm, including two secondary stress tests on the hybrid. Bias adds 0.08 rad/s to all yaw readings. Late shifts the sensor history by one 100 ms step. Both keep the command history unchanged.

| Condition | Earlier | Refit | Direct | Hybrid | Hybrid p95 | Hybrid + bias | Hybrid late |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| Reference | **19.54** | 31.47 | 36.99 | 36.75 | 119.95 | 50.71 | 64.12 |
| Longer lag | 95.90 | 36.90 | 31.35 | **28.86** | 79.57 | 41.62 | 48.93 |
| Lower grip | 52.66 | 42.71 | 44.86 | **40.00** | 113.48 | 44.46 | 57.14 |
| Both | 110.16 | 47.15 | 38.90 | **33.89** | 92.81 | 39.23 | 51.76 |

* On reference drives the hybrid lost 17.21 mm to the earlier model (95% interval 15.85 to 18.68 mm). Position alone went from 14.35 to 27.66 mm. Even the refit was significantly better than the hybrid here. The hybrid's worst single reference score was 319 mm, against 125 mm for the earlier model.
* With lag and lower grip together the hybrid gained 76.27 mm over the earlier model (73.92 to 78.73 mm). Position alone went from 85.22 to 25.14 mm. The gain over the refit was 13.26 mm (12.25 to 14.37 mm).
* In the least excited quarter of histories the hybrid averaged 60.82 mm, close to the direct model's 61.07 mm and refit's 61.20 mm. On the remaining histories these values were 26.22, 30.34 and 32.34 mm. A standstill tells us little about lag under a future turn. Keep a conservative prior in that regime.
* Under yaw bias in the longer-lag condition the direct model beat the hybrid, 32.04 versus 41.62 mm. A one-step delay increased the hybrid error in every condition. Compare with [sensor integrity checks](../motion_health/README.md) before considering learned control.

Do not use a simulated error percentile as a stopping distance. The hardware checks still need effective wheel geometry, independently timed command and feedback captures, an external pose reference, drive-specific lags and observed stopping under different loads. Evaluate complete runs with unseen sessions and surfaces.

## Reproduction record

An independent rerun of all 34,816 physical simulations reproduced the source archives byte for byte. The same environment reproduced the refit, direct and hybrid exports by training from scratch, then regenerated the evaluated path and fault archives, summary and refitted terrain correction byte for byte. Report SHA-256 is `08cce916e2ec63acb190b446c7aa2fcec7ded8f52988251c9a7450e456a52924`. The report records the simulation manifests, evaluation code and four fitted model identities. Fixed-model replay cannot quantify variation across training seeds.
