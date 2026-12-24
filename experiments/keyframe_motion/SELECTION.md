# Frozen reader for the 5 Hz experiment

[Protocol and required comparisons](PROTOCOL.md) · [Architecture and fitting](FIT.md)

Choose `dense_bias` at epoch 14 for all primary, timing, calibration and stress comparisons. This decision precedes test scoring. The reader has 20,355 fitted parameters. It sees one stereo observation every 200 ms when available, compares with a short anchor and an anchor one second back when distinct, and updates a recurrent state. Its residual vector is limited to 4 mm multiplied by the combined visual weight. No visual edge means zero offset change. Every 100 ms it still uses measured angular rate and issued drive requests.

Training used 2,560 simulated trajectories. The 1,408 development replays comprise 384 mixed drives plus four views each of 128 uniform and 128 low-progress motions. The selection objective combines mean final, 95th percentile final and mean path error with the [specified weights](FIT.md). Its units below are mm. The objective differs from a mean final distance.

| Development method | Best epoch | Composite |
| --- | ---: | ---: |
| Command and gyro | — | 638.72 |
| Fixed short only | — | 147.15 |
| Fixed with intermittent long matches | — | 127.57 |
| Fixed with frequent long matches | — | 111.29 |
| No recurrence, frequent | 28 | 58.21 |
| Recurrent short | 19 | 69.54 |
| Recurrent intermittent | 16 | 59.25 |
| Recurrent frequent | 29 | 56.79 |
| Recurrent short with residual | 21 | 61.53 |
| Recurrent intermittent with residual | 11 | 55.63 |
| Recurrent frequent with residual | 14 | **52.85** |

All three gain searches selected full weight whenever a strong edge is present, tying the corresponding fixed rule. There were 48 deterministic entries, including the prior and fixed rules. Long gains of zero reduce to the short schedule. The chosen reader's mean endpoint distances were 26.16, 31.03 and 28.40 mm for low-progress, uniform and mixed drives on development data.

* Numeric model SHA-256 `99c1b6fe9780bff47e95aaf162adf1969bd72452a30b57259ac5615b261f86bc`
* All development candidates SHA-256 `bd371a8805c14bdcc6b09dd6d2ff71215f7cb2813b24357b9de7b49ec92e2d59`

Use the earlier 10 Hz targeted dual model as the primary comparison. Keep all learned and fixed alternatives as diagnostic controls. Calibration and timing cannot alter this selection. If the primary criteria fail, retain the previous comparison point for controller work.
