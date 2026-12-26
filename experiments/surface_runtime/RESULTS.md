# Faster comparisons, with a cost for unused preparation

On **1,116 active stationary-depth checks with source history**, the original computation took 27.95 ms of median CPU time. The optimized calculation took 20.63 ms when run on demand. Preparing the earlier frame set ahead of time reduced the work remaining after release to **7.63 ms**. With that preparation charged back, the median was 20.75 ms.

The best default for a low-duty observer is to use `--cold`. Across all 225 nominal release windows, **zero** requested the extra comparison. Preparing the source on every nominal window would have added 13.27 ms of mean CPU work per release. If time available after release is the limiting factor, preparing during the transfer can still be useful.

## Numerical audit

The [criteria](PROTOCOL.md) were set at `dcaf524`. After a 44-start [software pilot](PILOT_SHA256SUMS), the camera and scoring implementation was frozen at `e511bb0`. The full replay reused the original 392 [stationary-depth requests](../static_witness/RESULTS.md). It added no independent placement trials.

| Cohort | Requests | Releases measured | Paired reviews | Active comparisons | Missing source among active | Optical fits | Extra withdrawals |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| Matched | 192 | 125 | 1,250 | 870 | 249 | 913 | 205 |
| Shifted appearance | 128 | 100 | 1,000 | 693 | 198 | 725 | 166 |
| Non-target | 72 | 0 | 0 | 0 | 0 | 0 | 0 |
| Total | 392 | 225 | 2,250 | 1,563 | 447 | 1,638 | 371 |

All 167 earlier holds stayed in the ledger. Each measured release supplied one source and six later sensor packets. Several controls share identical depths. The audit checked **1,575 packet records**, including the unfiltered crops and every retained 3D coordinate. All 2,250 single-policy outcomes matched their original receipts. This includes the measured evidence, gate, transforms, selected endpoint, numerical uncertainty and refusal reasons. Extra withdrawals count previously accepted history checks stopped by the independent depth evidence.

This equality also preserves the earlier errors. A shared reference shift in matched case 168 was withheld. Moving the visible obstacle with the bad reference restored the false confirmation. Matched 98 still confirmed a miss under the shared error. Faster execution cannot resolve either ambiguity.

## Time for the stationary-depth calculation

One CPU thread, interleaved methods, identical decoded controls. Each cell gives median / 95th percentile milliseconds. The first two rows use all 1,116 active cases with source history. The third uses the subset with usable stationary features. A missing source has no preparation cost.

| Cases and clock | Original | Cached original | Optimized on demand | Prepared, after release | Prepared, setup charged |
| --- | ---: | ---: | ---: | ---: | ---: |
| Active CPU | 27.95 / 36.86 | 11.42 / 16.99 | 20.63 / 25.27 | 7.63 / 10.08 | 20.75 / 24.87 |
| Active wall | 29.01 / 40.32 | 11.75 / 18.21 | 21.08 / 27.86 | 7.80 / 11.26 | 21.23 / 27.69 |
| Usable CPU, 622 | 29.35 / 37.87 | 12.87 / 18.02 | 21.16 / 25.80 | 8.15 / 10.64 | 21.39 / 26.00 |
| Uninformative CPU, 494 | 26.05 / 34.76 | 9.73 / 13.17 | 20.12 / 23.69 | 7.09 / 8.57 | 20.17 / 23.15 |
| Missing CPU, 447 | 9.57 / 12.85 | 9.47 / 12.75 | 7.62 / 9.55 | 7.58 / 9.43 | 7.58 / 9.43 |

Moving original source processing out of the critical interval explains much of the speed gain. Even against cached original data, the revised after-release computation saves work. On the 622 usable cases, the nearest-support comparison alone fell from 2.89 / 6.82 to 0.86 / 2.26 ms of CPU time. Source preparation took 13.05 / 15.23 ms CPU and 13.27 / 17.14 ms wall over 225 captures.

Including setup, the prepared path used less CPU than the original on 1,116 of 1,116 active comparisons with history. The median paired saving was 6.81 ms. The on-demand path used less CPU on 1,114 of 1,116 and saved 6.90 ms at the median. With missing history it improved 435 of 447 measurements. These controls repeat physical starts. They do not represent 1,563 independent releases.

## Include checks that never ran

The [usage report](usage.py) charges any supplied source even when the observer never requests the comparison. These are **mean** CPU milliseconds per observed release across the 225 windows in each condition. Every skipped check contributes zero post-release work. These costs exclude the rest of the observer.

| Condition | Active | Original | On demand | Prepared after release | Setup charged |
| --- | ---: | ---: | ---: | ---: | ---: |
| Nominal | 0 | 0.00 | 0.00 | 0.00 | 13.27 |
| Genuine camera rotation | 224 | 29.19 | 21.08 | 7.93 | 21.20 |
| Shared fault | 223 | 28.86 | 20.93 | 7.75 | 21.02 |
| Small shared fault | 222 | 28.64 | 20.85 | 7.80 | 21.07 |
| Encoder fault caught by request history | 0 | 0.00 | 0.00 | 0.00 | 13.27 |

## Complete single-observer examples

Twelve interleaved calls per method per packet after warmup. Median CPU milliseconds cover the original single observer, including the optical fit when admitted. These examples were previously selected for illustration.

| Matched start and condition | Original | On demand | Prepared after release | Setup charged |
| --- | ---: | ---: | ---: | ---: |
| 168, nominal | 137.58 | 140.18 | 141.40 | 153.43 |
| 168, shared fault withheld | 69.00 | 63.23 | 52.02 | 65.16 |
| 168, true camera motion | 186.83 | 181.51 | 162.97 | 176.27 |
| 168, missing source | 175.52 | 167.26 | 165.84 | 165.84 |
| 168, moving obstacle hides shared error | 152.65 | 147.40 | 135.23 | 147.34 |
| 168, moving obstacle rejects genuine motion | 61.22 | 55.88 | 43.81 | 56.26 |
| 98, unresolved shared error | 185.07 | 178.46 | 164.55 | 177.72 |
| 98, true camera motion | 173.83 | 169.32 | 159.80 | 172.47 |

On the nominal packet the charged path was slower on all 12 calls. The time difference after release alone varied even when the check was skipped. The camera fit and telemetry work still dominate many accepted calls. File access, rendering, physical transfer and sensor acquisition are outside these measurements. Repeat on the intended device before deciding when to prepare geometry.
