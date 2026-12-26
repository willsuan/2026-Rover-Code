# Faster two-second forecasts with the same three fits

[Build and repeat](README.md) · [Protocol](PROTOCOL.md) · [Measured error](../RESULTS.md)

**Keep the compact CPU reader for offline replay.** With seven recorded proposals the rational CPU model took 0.166 / 0.161 ms median versus 2.161 / 1.851 ms for the original PyTorch ensemble in two timing orders. A reduced PyTorch reader with no training heads and just one history encoding took 1.731 / 1.430 ms. The rational CPU path was about 8.9–10.5 times faster than this reduced version. The original recordings are from a Husky. The computer was an Apple M4 laptop. No CU controller or onboard deadline was exercised.

**Share only when the proposals have common beginnings.** With 48 branching alternatives a typical menu needed only 505 of 960 updates. Sharing cut the rational median from 1.051 / 1.050 ms to 0.558 / 0.565 ms. With seven recorded proposals the mean number stayed at 140 of 140. In that comparison sharing sometimes cost extra. A large unstructured menu is also a case where the vectorized physical baseline is cheaper than the neural ensemble. Keep the physical control in cost tests.

## Numerical discrepancy

Each row checks 5,916 proposals, 115,392 requested steps, and 107,157 distinct steps after within-menu sharing. These are numerical tests, including fault replays, partial sequences, repeated observations, synthetic alternatives and 128-plan menus. They are not independent vehicle trials. Saved models from all three seeds remain frozen. The largest deviations below are against the original PyTorch readers. Sharing and independent evaluation returned bit-identical arrays for all four native readers.

| Model | Activation | Position µm | Wrapped angle µrad | Final spread µm |
|---|---|---:|---:|---:|
| Selected teacher | Standard | 0.0600 | 0.0378 | 0.0409 |
| Selected teacher | Rational | 0.0434 | 0.0397 | 0.0355 |
| Inertial | Standard | 0.0688 | 0.0715 | 0.0611 |
| Inertial | Rational | 0.0696 | 0.1033 | 0.0654 |

The engineering tolerances were 10 µm and 10 µrad. The largest component difference for the fitted prior was under 2 × 10⁻¹⁵ in its native units. The selected teacher package weighs 158,044 compressed bytes, including both physical fits. Its actual gravel error averaged **112.5 mm**. Numerical agreement cannot resolve undercoverage of the [error circle](../calibration/RESULTS.md), unstable contact or any obstacle near a decision boundary.

## Scope of timing

- One CPU thread, release C++17, AppleClang 21, NumPy 1.26.4, PyTorch 2.8.0. Each cell gives first / reversed order. For each population and size, draw 120 histories after eight warmups. The draw sequence is fixed and repeated. Shuffle readers per call and reverse both that order and the order of population sizes in the second pass. The host ran other work. These are elapsed call times on this host.
- From one admitted history and a menu to returned poses. All learned implementations include the three predictions, integration of their mean rates and calculation of seed disagreement. The native readers additionally return the prior path and disagreement at every step. Exclude model construction, acquisition, decoding, admission, comparison, planning and rendering. The physical reader uses saturated dynamics alone. Its column of neural updates is empty.
- Recorded uses the same proposal sampler as the [initial timing](../timing.py). Branch keeps five common ticks, then at most four continuations for another five ticks, with distinct turn inputs at tick ten. Unique varies the initial turn immediately. The timing menus combine commands with a common history for computation tests. No additional measured interventions were obtained.
- The exact menu and output digests matched across both timing orders for every size and population. Every neural forecast was also compared with the full reader outside the timer. The largest discrepancy was below 0.080 µm or µrad. All times below include outliers. The saved report also has the 99th percentile.

| Population | Plans | Reader | Mean updates | Median ms | p95 ms | Maximum ms |
|---|---:|---|---:|---:|---:|---:|
| recorded | 1 | Physical | — | 0.203 / 0.177 | 0.492 / 0.447 | 0.640 / 0.521 |
| recorded | 1 | Full PyTorch | 20 | 1.669 / 1.241 | 3.067 / 2.872 | 3.284 / 3.084 |
| recorded | 1 | Reduced PyTorch | 20 | 1.023 / 0.968 | 2.416 / 2.273 | 2.593 / 2.561 |
| recorded | 1 | Native | 20 | 0.056 / 0.054 | 0.134 / 0.120 | 0.180 / 0.151 |
| recorded | 1 | Native shared | 20.0 | 0.057 / 0.051 | 0.122 / 0.127 | 0.137 / 0.134 |
| recorded | 1 | Rational | 20 | 0.034 / 0.031 | 0.095 / 0.085 | 0.109 / 0.130 |
| recorded | 1 | Rational shared | 20.0 | 0.034 / 0.030 | 0.093 / 0.091 | 0.105 / 0.113 |
| recorded | 7 | Physical | — | 0.266 / 0.229 | 0.585 / 0.520 | 0.840 / 0.729 |
| recorded | 7 | Full PyTorch | 140 | 2.161 / 1.850 | 3.991 / 3.782 | 4.208 / 4.163 |
| recorded | 7 | Reduced PyTorch | 140 | 1.730 / 1.430 | 3.197 / 3.059 | 3.577 / 3.469 |
| recorded | 7 | Native | 140 | 0.328 / 0.325 | 0.703 / 0.694 | 0.751 / 0.725 |
| recorded | 7 | Native shared | 140.0 | 0.347 / 0.326 | 0.709 / 0.694 | 0.762 / 0.733 |
| recorded | 7 | Rational | 140 | 0.165 / 0.161 | 0.467 / 0.455 | 0.522 / 0.483 |
| recorded | 7 | Rational shared | 140.0 | 0.224 / 0.161 | 0.470 / 0.453 | 0.583 / 0.476 |
| recorded | 48 | Physical | — | 0.635 / 0.468 | 1.184 / 1.000 | 1.379 / 1.258 |
| recorded | 48 | Full PyTorch | 960 | 4.394 / 3.557 | 7.635 / 6.117 | 9.375 / 7.021 |
| recorded | 48 | Reduced PyTorch | 960 | 3.892 / 2.958 | 6.638 / 5.516 | 7.783 / 6.127 |
| recorded | 48 | Native | 960 | 2.674 / 2.287 | 4.499 / 4.468 | 4.569 / 4.590 |
| recorded | 48 | Native shared | 947.6 | 2.386 / 2.319 | 4.485 / 4.382 | 4.568 / 4.839 |
| recorded | 48 | Rational | 960 | 1.299 / 1.092 | 2.930 / 2.900 | 3.066 / 2.950 |
| recorded | 48 | Rational shared | 947.6 | 1.233 / 1.058 | 2.942 / 2.876 | 3.053 / 2.948 |
| branch | 1 | Physical | — | 0.202 / 0.179 | 0.475 / 0.414 | 0.665 / 0.515 |
| branch | 1 | Full PyTorch | 20 | 1.549 / 1.199 | 2.972 / 2.835 | 3.365 / 2.963 |
| branch | 1 | Reduced PyTorch | 20 | 1.109 / 0.961 | 2.562 / 2.154 | 3.395 / 2.465 |
| branch | 1 | Native | 20 | 0.059 / 0.054 | 0.130 / 0.120 | 0.147 / 0.164 |
| branch | 1 | Native shared | 20.0 | 0.056 / 0.051 | 0.133 / 0.122 | 0.185 / 0.137 |
| branch | 1 | Rational | 20 | 0.034 / 0.031 | 0.093 / 0.091 | 0.138 / 0.131 |
| branch | 1 | Rational shared | 20.0 | 0.035 / 0.031 | 0.094 / 0.085 | 0.134 / 0.095 |
| branch | 7 | Physical | — | 0.248 / 0.226 | 0.566 / 0.553 | 0.891 / 0.714 |
| branch | 7 | Full PyTorch | 140 | 1.837 / 1.798 | 3.618 / 3.516 | 3.822 / 4.815 |
| branch | 7 | Reduced PyTorch | 140 | 1.435 / 1.411 | 3.061 / 3.064 | 3.720 / 3.398 |
| branch | 7 | Native | 140 | 0.338 / 0.323 | 0.697 / 0.674 | 0.747 / 0.707 |
| branch | 7 | Native shared | 95.0 | 0.246 / 0.237 | 0.501 / 0.494 | 0.526 / 0.536 |
| branch | 7 | Rational | 140 | 0.162 / 0.159 | 0.462 / 0.452 | 0.474 / 0.462 |
| branch | 7 | Rational shared | 95.0 | 0.118 / 0.114 | 0.327 / 0.319 | 0.349 / 0.330 |
| branch | 48 | Physical | — | 0.523 / 0.472 | 1.119 / 1.031 | 1.491 / 1.437 |
| branch | 48 | Full PyTorch | 960 | 3.824 / 3.978 | 6.732 / 6.977 | 7.619 / 7.674 |
| branch | 48 | Reduced PyTorch | 960 | 3.272 / 3.172 | 6.146 / 5.843 | 6.432 / 6.403 |
| branch | 48 | Native | 960 | 2.190 / 2.473 | 4.313 / 4.412 | 4.616 / 4.608 |
| branch | 48 | Native shared | 505.0 | 1.286 / 1.273 | 2.501 / 2.454 | 2.567 / 2.547 |
| branch | 48 | Rational | 960 | 1.051 / 1.050 | 2.921 / 2.925 | 3.354 / 2.984 |
| branch | 48 | Rational shared | 505.0 | 0.558 / 0.565 | 1.584 / 1.564 | 1.614 / 1.595 |
| unique | 1 | Physical | — | 0.171 / 0.179 | 0.448 / 0.425 | 0.611 / 0.551 |
| unique | 1 | Full PyTorch | 20 | 1.176 / 1.168 | 2.798 / 2.545 | 3.282 / 2.825 |
| unique | 1 | Reduced PyTorch | 20 | 0.916 / 0.935 | 2.356 / 2.129 | 2.593 / 2.294 |
| unique | 1 | Native | 20 | 0.051 / 0.053 | 0.122 / 0.117 | 0.132 / 0.161 |
| unique | 1 | Native shared | 20.0 | 0.052 / 0.052 | 0.124 / 0.113 | 0.147 / 0.130 |
| unique | 1 | Rational | 20 | 0.030 / 0.030 | 0.089 / 0.085 | 0.115 / 0.096 |
| unique | 1 | Rational shared | 20.0 | 0.031 / 0.030 | 0.092 / 0.079 | 0.101 / 0.112 |
| unique | 7 | Physical | — | 0.254 / 0.216 | 0.608 / 0.515 | 0.738 / 0.607 |
| unique | 7 | Full PyTorch | 140 | 1.842 / 1.646 | 3.847 / 3.471 | 4.494 / 4.252 |
| unique | 7 | Reduced PyTorch | 140 | 1.616 / 1.372 | 3.065 / 2.916 | 3.322 / 3.307 |
| unique | 7 | Native | 140 | 0.336 / 0.331 | 0.699 / 0.680 | 0.750 / 0.751 |
| unique | 7 | Native shared | 140.0 | 0.338 / 0.324 | 0.693 / 0.677 | 1.788 / 0.737 |
| unique | 7 | Rational | 140 | 0.163 / 0.160 | 0.457 / 0.442 | 0.509 / 0.488 |
| unique | 7 | Rational shared | 140.0 | 0.165 / 0.160 | 0.457 / 0.437 | 0.485 / 0.466 |
| unique | 48 | Physical | — | 0.565 / 0.493 | 1.173 / 1.050 | 1.342 / 1.212 |
| unique | 48 | Full PyTorch | 960 | 4.250 / 3.632 | 7.175 / 6.531 | 7.591 / 7.659 |
| unique | 48 | Reduced PyTorch | 960 | 3.628 / 3.100 | 6.236 / 6.312 | 6.364 / 6.743 |
| unique | 48 | Native | 960 | 2.527 / 2.398 | 4.490 / 4.404 | 4.849 / 4.691 |
| unique | 48 | Native shared | 960.0 | 2.545 / 2.361 | 4.525 / 4.457 | 4.753 / 4.535 |
| unique | 48 | Rational | 960 | 1.093 / 1.095 | 2.916 / 2.912 | 3.025 / 2.950 |
| unique | 48 | Rational shared | 960.0 | 1.116 / 1.085 | 2.922 / 2.899 | 3.014 / 2.979 |

## Reproducibility

The two parity passes reproduced all numerical outputs. The standalone C++ test passed with address and undefined-behavior instrumentation. Tests additionally cover strict layouts, missing data, duplicate and near-duplicate commands, reversed proposals, shared-reader concurrency, unsupported weights, signed axes and prefixes. Timing distributions will vary. Keep the original recordings and fitted packages out of shared artifacts.

| Artifact | SHA-256 |
|---|---|
| Teacher | `57b24fbf3b17bd6303eff97a11078116c944d10e0a18ec3d9fccb6545e649d36` |
| Inertial | `8b4d2b4689fd0d163bc5dc6e477574271b5114f1d66eeb9f30d61a5f22a5539a` |
| Parity | `57d06d31e093a6ab0a18ef12037545ce7608316199e195b8b207d02d55395352` |
| Timing | `6a039a6c9129b6b2bb14eb02ee40952884d8e518f4ef471d878cf44c04a31478` |
