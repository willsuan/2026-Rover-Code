# Does more complex ML predict carbon on a new field?

**Small average gain, larger error on the hardest field.** A nonlinear Gaussian kernel cut visible-light RMSE by 1.4% and MAE by 11.2% versus ridge. It improved three of six fields. On F, RMSE increased from 4.431 to 5.431 g/kg. Neither the kernel model nor partial least squares (PLS) met the [predefined consistency test](PROTOCOL.md) in any wavelength range. Keep linear ridge as a benchmark.

These are **386 Swiss laboratory reflectance spectra** from 188 locations, with measured soil organic carbon as the target. Different depths and dates share locations. There are six held-field tests. This exploratory follow-up reuses samples from the [original analysis](../soil_study/README.md). It cannot establish unknown compound identities, absorbance or fluorescence performance, or accuracy on the rover.

## Primary test · 420–780 nm

Each outer test reserves one complete field. Settings are selected by separately holding out each of the other five fields. The model then fits those five fields together. Results combine the outer predictions, counting each sample once. Root mean squared error (RMSE), mean absolute error (MAE) and bias (estimate minus reference) use g/kg. The last two columns give the mean and maximum of the six field RMSEs.

| Model | RMSE | MAE | Bias | R² | Mean field | Worst field |
|---|---:|---:|---:|---:|---:|---:|
| Training mean | 6.792 | 5.902 | −0.009 | −0.255 | 6.684 | 8.909 |
| Single brightness feature | 7.028 | 6.123 | +0.229 | −0.344 | 6.939 | 9.152 |
| Linear ridge | 3.593 | 2.953 | +0.101 | 0.649 | 3.584 | 4.431 |
| PLS | 3.735 | 3.116 | +0.063 | 0.620 | 3.720 | 4.513 |
| Gaussian kernel ridge | 3.544 | 2.622 | −0.958 | 0.658 | 3.368 | 5.431 |

| Held field | Rows | Linear RMSE | PLS RMSE | Kernel RMSE | Kernel bias | Kernel R² |
|---|---:|---:|---:|---:|---:|---:|
| A | 70 | 3.041 | 3.786 | 3.270 | +0.392 | 0.209 |
| B | 70 | 4.154 | 4.151 | 2.223 | +1.334 | 0.723 |
| C | 70 | 3.519 | 3.537 | 4.635 | −2.393 | −1.156 |
| D | 70 | 2.859 | 3.008 | 2.523 | −1.250 | 0.729 |
| E | 53 | 3.500 | 3.328 | 2.126 | −0.039 | 0.462 |
| F | 53 | 4.431 | 4.513 | 5.431 | −4.410 | −2.977 |

The kernel improved B by 1.93 g/kg but systematically underestimated F. A negative R² means an evaluation subset's own mean, known only in hindsight, would have smaller squared error. The training-mean baseline remains the usable constant predictor.

## Secondary comparisons

| Input | Ridge RMSE | PLS RMSE | Kernel RMSE | Inner choice RMSE | Kernel wins vs ridge |
|---|---:|---:|---:|---:|---:|
| 420–780 nm | 3.593 | 3.735 | 3.544 | 3.544 | 3/6 |
| 350–1000 nm | 3.464 | 3.610 | 3.424 | 3.529 | 5/6 |
| 350–2500 nm | 3.233 | 3.620 | 3.527 | 3.652 | 2/6 |

- **Inner choice** picks the family and settings with the smallest training-only validation error. It selected the kernel on all six visible tests. At 350–1000 nm the kernel improved five fields but increased F's RMSE from 3.837 to 5.895. Wider wavelength ranges are diagnostics. The same spectra underlie all three rows.
- **The choice of validation split mattered.** The original ridge study tested the same six fields, tuning on locations within the development fields. It reported 3.370 visible and 2.876 full-range RMSE. Tuning on entire fields here gave 3.593 and 3.233. Extending the ridge grid by four decades changed none of the 18 choices. The nonlinear model selected the smallest tested exponent multiplier in 16 of 18 fits. Optimal kernel width remains uncertain.
- [Aggregate results](summary.json) contain per-field scores in `results` and training-only settings and inner RMSE in `folds`. No raw measurements, individual predictions or fitted coefficients are redistributed.

## Reproduce

Use Python 3.11 with the [original study requirements](../soil_study/requirements.txt) from the repository root. Obtain the original `Zenodo_upload.zip` from [version 1.0](https://doi.org/10.5281/zenodo.10691695) outside the checkout.

```sh
python -m pip install -r tools/science_review/soil_study/requirements.txt
export OPENBLAS_NUM_THREADS=1 VECLIB_MAXIMUM_THREADS=1 OMP_NUM_THREADS=1
python -B -m pytest -p no:cacheprovider -q tools/science_review/soil_models
python -B -m tools.science_review.soil_models.compare /path/to/Zenodo_upload.zip --check
```

Omit `--check` to print the aggregate report. The check compares the full six-decimal report exactly. Numerical libraries can affect final digits. One local single-thread run took about 40 seconds to verify and parse the source, plus 5 seconds to score all three windows. Tests use only synthetic data and the aggregate report.

**Credit.** Simon Oberholzer with Laura Summerauer (2024), [Swiss field dataset and R codes](https://doi.org/10.5281/zenodo.10691695), version 1.0, [CC BY 4.0](https://creativecommons.org/licenses/by/4.0/). See the [original publication](https://doi.org/10.5194/soil-10-231-2024). This analysis changes validation and model selection and computes new aggregate metrics.
