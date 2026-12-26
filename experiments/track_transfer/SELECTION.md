# A close decision on grass

[Registered split](PROTOCOL.md) · [Model budget](TRAINING.md) · [Frozen identities](selection.json)

Use the saturated response as the independent control and the residual with a slowly averaged teacher as the challenger. Both choices minimize the mean two-second error in the same six development files. The 727 overlapping windows include 214 command changes. Outcomes on this page have already been used to select models. A held site is required.

| Model | Mean endpoint mm | p95 mm | Mean path mm |
|---|---:|---:|---:|
| Hold recent motion | 273.36 | 1017.16 | 127.47 |
| Integrate commands | 378.95 | 1022.90 | 172.40 |
| Linear with delay | 133.42 | 304.07 | 71.93 |
| Saturated | 69.95 | 175.58 | 41.83 |
| Half of recent discrepancy | 82.10 | 195.64 | 49.05 |
| Full recent discrepancy | 109.80 | 249.81 | 64.36 |
| Commands alone with 11 taps | 72.42 | 159.23 | 42.96 |
| Taps and saturation averaged | 70.06 | 166.67 | 41.65 |
| Direct recurrent | 64.25 | 153.97 | 39.69 |
| Physical loss | 60.60 | 147.87 | 38.05 |
| Physical with teacher | 60.51 | 150.43 | 38.08 |
| Teacher with variance and covariance | 60.60 | 147.10 | 38.15 |
| Teacher with supply adjustment | 60.80 | 150.49 | 38.33 |
| Inertial and command history alone | 60.64 | 145.98 | 38.29 |

The challenger gained 9.44 mm on average, with a whole-file bootstrap interval of −0.43 to +17.39 mm. It won on five of six files, or 445 of the 727 individual windows. The difference between training with and without a teacher was far smaller. The full range of mean errors among the five residual alternatives is less than 0.3 mm. Distinguish the effect of residual learning from the extra loss.

## Additional diagnostic

Freeze the 90th percentile of endpoint errors on development. Also compute the corresponding percentile after dividing the error by the root mean square dispersion of the three seed endpoints around their ensemble prediction, with a 20 mm noise term added in quadrature. For the selected challenger the fixed radius is 118.49 mm and the scale multiplier is 4.8274. Use both on held cases. The scale is a measure of model disagreement. Neither construction gives a confidence guarantee under transfer.

The selection SHA-256 is `e7457914e589edfb6b14a15fcaaccda6b07387cd1cc547abab43a27218b8beae`. It binds the source, 18 learned fit records, identified response, development results and thresholds. The reserved CSV manifests were absent at selection. A different computational environment can change these identities. Preserve any independent reproduction separately.
