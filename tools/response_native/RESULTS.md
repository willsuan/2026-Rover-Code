# Replaying the learned planner on three CPU builds

[Build and rerun](README.md) · [Protocol](PROTOCOL.md) · [Forecast accuracy](../../experiments/visual_response/RESULTS.md)

**Use the shared C++ decoder for high-throughput offline comparisons on this host.** Keep the original numerical implementation for scoring. Prefix sharing preserved the selected command, path and objective identities of the corresponding unshared C++ solver on all 1,179 problems. Switching from NumPy to C++ did change floating-point values. None of the 12 comparisons exceeded the specified steering or matched-forecast thresholds.

## Computation

The test used the same histories in each comparison, taken from 256 simulated drives. Each call fits the history once and evaluates 48 proposals over 20 steps. All methods therefore offered 56,592 plans. Across both rounds of the line search, the prefix tree reduced recurrent transitions from 1,131,840 to 811,400 per view, a **28.31% reduction**. Each transition is evaluated for the original and reflected view. The implementation retains the original proposal order and expands every result. It does not cap the search or eliminate alternatives.

Measured wall time in **milliseconds**, with other training, rendering and replay work active on an Apple M4. Each cell gives first run / independent repeat. Standard uses the platform activation. Rational uses the bounded approximation. The repeated benchmark had to reproduce every numerical record exactly. Scheduling and load changed between runs. Compare variants inside each set.

| Backend | Variant | Median | p95 | p99 | Maximum |
|---|---|---:|---:|---:|---:|
| Portable | NumPy | 17.52 / 18.54 | 36.74 / 40.99 | 49.19 / 51.19 | 68.23 / 78.58 |
| Portable | Standard | 11.67 / 12.07 | 33.13 / 35.22 | 46.72 / 49.24 | 68.23 / 73.79 |
| Portable | Standard shared | 9.32 / 9.94 | 29.17 / 33.73 | 37.91 / 46.97 | 56.08 / 56.56 |
| Portable | Rational | 8.55 / 9.91 | 28.96 / 32.20 | 40.75 / 47.06 | 54.01 / 63.26 |
| Portable | Rational shared | **7.07 / 7.26** | 27.06 / 29.73 | 39.82 / 43.22 | 62.39 / 63.02 |
| OpenBLAS | NumPy | 17.62 / 18.26 | 37.73 / 43.49 | 50.63 / 56.13 | 79.76 / 106.10 |
| OpenBLAS | Standard | 10.86 / 11.39 | 31.18 / 33.02 | 42.86 / 44.44 | 61.85 / 55.15 |
| OpenBLAS | Standard shared | 9.04 / 8.74 | 30.37 / 32.50 | 41.51 / 46.40 | 63.37 / 63.17 |
| OpenBLAS | Rational | 7.39 / 7.19 | 28.27 / 29.73 | 40.76 / 39.92 | 63.98 / 54.07 |
| OpenBLAS | Rational shared | **6.62 / 5.99** | 27.32 / 28.08 | 35.64 / 38.86 | 52.31 / 53.47 |
| Accelerate | NumPy | 17.38 / 18.23 | 40.15 / 39.48 | 50.12 / 50.32 | 72.57 / 66.24 |
| Accelerate | Standard | 8.92 / 8.94 | 30.42 / 32.22 | 42.95 / 42.81 | 65.52 / 57.73 |
| Accelerate | Standard shared | 7.08 / 7.22 | 27.69 / 29.37 | 35.23 / 41.84 | 48.77 / 81.40 |
| Accelerate | Rational | 5.73 / 5.44 | 25.58 / 28.08 | 35.91 / 39.12 | 49.83 / 55.03 |
| Accelerate | Rational shared | **4.83 / 4.93** | 25.16 / 25.48 | 38.99 / 37.55 | 52.95 / 59.76 |

For the last row, 955 / 957 of 1,179 paired decisions ran faster than NumPy. The paired median saving was 10.20 / 10.58 ms. The p99 sometimes grew when enabling sharing, despite a lower median. The planner also needs measurements, camera processing, scheduling and transport. None are included. This is not a deadline guarantee. Repeat on the intended processor at representative thermal and camera load.

## Numerical comparison

These are maxima across all cases and backends. The matched rows evaluate the exact proposal batches offered to the reference solver. Selected rows permit the different solvers to choose independently. The position comparison uses the planar Euclidean norm.

| Maximum disagreement from NumPy | Standard | Rational |
|---|---:|---:|
| Matched position, µm | 0.0764 | 0.0808 |
| Matched heading, µrad | 0.0820 | 0.0924 |
| Selected position, µm | 0.308 | 0.435 |
| Selected heading, µrad | 0.679 | 0.712 |
| Speed, anywhere in the proposal, mm/s | 0.00125 | 0.00280 |
| Speed, first two controls, mm/s | 0.00125 | 0.00280 |
| Absolute objective change under reference | 3.03 × 10⁻⁷ | 4.00 × 10⁻⁷ |

Only one complete command plan per standard variant matched the NumPy array exactly. None did for the rational variant. The threshold of 1 mm/s concerns numerical regression. These differences do not establish actuator resolution or equivalence when the next photograph and the next plan depend on the previous command.

## Reproduction

Python 3.11.15, NumPy 1.26.4, pybind11 2.13.6, AppleClang 21, OpenBLAS 0.3.34, one numerical thread per process. All three native builds passed CTest and the 39 Python comparison tests. The portable C++ test also passed address and undefined behavior checks. The reports include the input archive identity, exact code identities and forecast profile. The per-run timing files reference the corresponding report.

| Backend | SHA-256 of numerical result |
|---|---|
| Portable | `2cfe318aed6e75ba928b55d909856f54e60b8d7966ab3517a965a45d7b847aa4` |
| OpenBLAS | `13789eae7a4185a47cdafb9b9dca98342480f1d45726c5a3da61cc8331f820bd` |
| Accelerate | `883e697bc54f5d7ac210b0b627a402a923e7df189581493b85d5f0dff777d535` |
