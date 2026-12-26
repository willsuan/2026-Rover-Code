# Response memory on development starts

The [selection](../locks/memory.json) has SHA-256 `422f9e235e7a7e232028999edde9ab9269fd428e376968765266967f24cb671d`. Retain all six conditions, the three-seed mean and the task-weighted request as primary under the [protocol](PROTOCOL.md). The input designs were frozen before collecting the simulated calibration records. The test of usefulness requires unchanged holds, no extra selected strikes and a positive lower bound on gains. No threshold has been moved to accommodate a better forecast.

Each row below uses the same 1,024 starts, seven continuations and the same support check. The 241 starts at rest have no recent request on either side. A strike means a selected continuation hits a simulated obstacle. The probabilities have yet to be calibrated at this stage.

| Reader | Mean at rest, mm | Mean in motion, mm | Mean overall, mm | 95th percentile overall, mm | Useful choices | Strikes |
|---|---:|---:|---:|---:|---:|---:|
| Original wheel-free mixture | 51.57 | 34.97 | 38.88 | 99.92 | 882 | 49 |
| New weights without memory | 51.54 | 34.77 | 38.72 | 100.39 | 886 | 49 |
| Straight pulses | 43.12 | 34.38 | 36.43 | 97.25 | 892 | 52 |
| Mirrored turns | 44.28 | 34.50 | 36.80 | 96.57 | 882 | 51 |
| Information design | 36.42 | 34.22 | 34.74 | 93.75 | 892 | 52 |
| Task design | 36.15 | 34.15 | 34.62 | 93.04 | 893 | 52 |

Task memory reduced mean error at rest by 15.39 mm relative to the same weights without memory. It improved 187 starts and worsened 54. Both designed profiles produced three additional strikes on these uncalibrated development choices. The comparison after calibration is still required.

The two cluster fits matched, including the model identity `9bc08b8172013eb155fd53e3b04494ee75abcd6aa9d5cf0eba54b17dc6e3c3fb`. Two development passes on the same host produced identical files. Replaying from the same weights, source and previous reader on a different CPU produced identical seven action arrays. Maximum absolute differences were under 0.000002 across the reported state channels and 0.000017 in probability. Keep the cluster outputs as reference. Do not infer hardware repeatability or transfer to different terrain from this replay.

## Corrected record pairing

The original selection was `2ec98e3041ab6abb62b3e3403ce35ca9d653fd9ffef77e22061d81a7cb786680`. The stale-memory test stopped at the source check because the adapter compared a nominal pad recording to a shifted history. The [fix](dataset.py) validates the nominal source independently and checks the matched scene index and correspondences. The dataset code hash participates in the model identity. With that change, two more runs on the same CPU family produced fit `1c827591e813311a1688d74b26a2c42f127b58d6ddec396caba5c2786f93a1ea`. Every parameter of all three members and all 53 development arrays, including every choice, were unchanged. The revised selection above binds these identical decisions to the corrected software. There was no re-selection. Repeat calibration and the other comparisons before scoring the stale-memory case.
