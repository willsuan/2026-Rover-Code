# Can the optics model avoid impossible predictions?

**The planned two-band model failed.** It gave physically plausible signs at the cost of larger errors. An exploratory fit through zero cut pooled error by 62% on these 24 records, but made one brook worse. On a [separate coastal archive](../stream_external/README.md) the gain shrank to 2.4% and a negative estimate returned. Keep the original comparison available and these alternatives confined to research.

## What changed

The [original study](../stream_study/README.md) used the 96 station and date pairs in [Fichot and colleagues, Harvard Forest HF459 v1, 2026](https://doi.org/10.6073/pasta/8c70d34ad58a58021dea56acf49e8523) ([CC0](https://creativecommons.org/publicdomain/zero/1.0/)). We reuse its source checks, 451 signed absorption coefficients from 250–700 nm in m⁻¹ and independent dissolved organic carbon (DOC) values in mg C/L. All optical limits, weights and regression parameters come from training rows alone. The archive had already been examined before this follow-up.

We wrote [the first nine comparisons](PROTOCOL.md) before fitting them. The primary test pitted a robust regression of spectral ratios (`shape`, 254 and 365 nm) against two-component partial least squares (PLS) with negative predictions replaced by zero (`floor`). The original PLS predictions remain visible. After inspecting subgroup errors we added [four exploratory alternatives](ANCHORS.md) marked `post_`. Forcing a PLS fit through the origin (`post_zero`) leaves the signs of individual wavelength weights unconstrained. A zero spectrum gives a zero prediction, but another spectrum can give a negative result.

## Holding out both brook and year

We trained on the other brook through 2024. The 16 Arthur observations had 24 Nelson training rows. The eight Nelson observations had 48 Arthur training rows. All 24 test observations are from 2025. Errors in mg C/L count each observation once. RMSE is root mean squared error, MAE is mean absolute error, bias is prediction minus lab and worst is the largest absolute miss. The last column counts predictions below zero.

| Model in [results.csv](results.csv) | RMSE | MAE | Bias | Worst | Arthur RMSE | Nelson RMSE | Negative |
|---|---:|---:|---:|---:|---:|---:|---:|
| `pls` | 1.582 | 1.371 | -1.169 | 2.091 | 1.873 | 0.696 | 3 |
| `floor` | 1.513 | 1.309 | -1.107 | 2.065 | 1.786 | 0.696 | 0 |
| `line` | 1.432 | 1.011 | 0.103 | 4.388 | 1.578 | 1.080 | 0 |
| `origin` | 2.114 | 1.492 | 0.712 | 5.645 | 1.578 | 2.903 | 0 |
| `ratio` | 4.418 | 2.876 | 2.096 | 12.477 | 1.538 | 7.337 | 0 |
| `shape` | 3.198 | 2.225 | 1.443 | 8.527 | 1.453 | 5.145 | 0 |
| `multishape` | 2.090 | 1.566 | 0.853 | 4.790 | 1.330 | 3.093 | 0 |
| `median` | 5.672 | 3.605 | 2.661 | 16.447 | 1.776 | 9.498 | 0 |
| `hybrid` | 3.024 | 1.962 | 1.163 | 8.527 | 0.694 | 5.145 | 0 |
| `post_switch` | 0.679 | 0.587 | -0.385 | 1.692 | 0.671 | 0.696 | 0 |
| `post_zero` | 0.602 | 0.360 | 0.053 | 1.898 | 0.478 | 0.794 | 0 |
| `post_taper` | 0.597 | 0.483 | -0.281 | 1.692 | 0.540 | 0.696 | 0 |
| `post_bounds` | 1.332 | 1.136 | -0.934 | 2.065 | 1.602 | 0.432 | 0 |

- The three original negative estimates were all at Upper Arthur, reaching −0.848 mg C/L. Flooring changed those same three values. The shape model lost to flooring even after omitting any one test date from scoring. Its RMSE was 1.256 to 1.877 mg C/L higher in those checks. The constrained 254 nm line (`line`) had a smaller pooled error than flooring, but more than doubled its worst miss.
- At 254 nm, 14 held-out readings were below their training range, eight above and two inside. The low group came entirely from Arthur and the high group from Nelson. Rejecting every extrapolation would therefore keep only 2 of 24 observations. All 24 count in every model score.
- On artificial rescalings just above and below the training minimum at 254 nm (±0.0001%), the largest prediction jumps were 2.242 mg C/L for `hybrid` and 2.465 for `post_switch`. Both original and zero-intercept PLS changed by less than 0.00003. This checks sensitivity to a hard cutoff with fixed spectral shape.

## How stable was the gain?

These checks reuse observations. They supply no independent estimate of future performance. Entries are pooled RMSE in mg C/L.

| Test | Count | Original PLS | Zero intercept | Tapered intercept |
|---|---:|---:|---:|---:|
| New brook, 2025 | 24 | 1.582 | 0.602 | 0.597 |
| Same brooks, 2025 | 24 | 0.512 | 0.510 | 0.512 |
| New brook, all years available to train on the other | 96 | 1.976 | 1.627 | 1.658 |
| New brook, 2024 trained on 2023 | 36 | 2.419 | 2.392 | 2.436 |

On the earlier split, zero-intercept MAE rose from 0.945 to 1.098 mg C/L. Its worst miss was still 10.640 mg C/L. [All 494 score rows](results.csv) include prediction extrema, station, optical-range and DOC subgroups where populated. `floored` counts interventions and `differs_from_pls` counts changes larger than 10⁻⁹ mg C/L. These scores establish neither instrument transfer nor superiority over a human analyst.

## Reproduce

Use the [six original CSVs and environment](../stream_study/README.md#reproduce). Set `ROVER_STREAM_SOURCES` to their directory and `OUT` to an empty output directory. From the repository root run

```sh
export ROVER_STREAM_SOURCES OPENBLAS_NUM_THREADS=1 VECLIB_MAXIMUM_THREADS=1 OMP_NUM_THREADS=1
python -B -W error -m tools.science_review.stream_followup.study "$ROVER_STREAM_SOURCES" \
  --check --benchmark --predictions "$OUT/followup.csv"
python -B -W error -m pytest -q -p no:cacheprovider tools/science_review/stream_followup
```

Omit `--predictions` and its file to verify without writing. [The browser check](summary.json) pairs `pls2` and `post_zero` by split and group. [The optional replay](../stream_fit.js) uses `RoverStreamFit.replayZero(rows, mode)` on the original three splits and full 250–700 nm grid. Its iterative score calculation matched all 144 predictions from the independent Python least squares calculation to within 10⁻⁹ mg C/L. The original `replay` keeps its centered fit.

On one arm64 Mac run with single-threaded NumPy 1.26.4, median and 95th percentile times for fitting and predicting both 2025 transfer folds together were 0.152/0.166 ms for PLS, 0.074/0.080 ms for zero intercept, 0.016/0.018 ms for the constrained line, 0.474/0.501 ms for shape and 1.426/1.461 ms for all models together. This covers 100 repeats after five warmups, excludes loading and does not measure rover latency.
