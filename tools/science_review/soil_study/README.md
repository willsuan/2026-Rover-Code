# Predicting soil organic carbon on a new field

**Visible-light error rose 39.5% when the test field was entirely new.** The visible model beat the training mean on every held-out field, yet it struggled to predict variation within fields C, E and F. Keep per-field errors visible before drawing conclusions from the pooled score.

This is an independent regression study of 386 Swiss **laboratory reflectance** spectra at 188 locations. It estimates the published soil organic carbon reference `Corg` in g/kg. It provides no performance estimate for the rover or a different optical system.

## Results

Every row received one out-of-fold prediction per comparison. RMSE is root mean squared error. MAE is mean absolute error. Bias is prediction minus reference. All three use g/kg.

| Held out | Model input | RMSE | MAE | Bias | R² |
|---|---|---:|---:|---:|---:|
| Locations within known fields | Training mean | 6.084 | 5.243 | −0.0002 | −0.007 |
| Locations within known fields | 420–780 nm | 2.416 | 1.907 | +0.042 | 0.841 |
| Locations within known fields | 350–2500 nm | 1.946 | 1.508 | +0.041 | 0.897 |
| Entire field | Training mean | 6.792 | 5.902 | −0.009 | −0.255 |
| Entire field | 420–780 nm | 3.370 | 2.696 | +0.036 | 0.691 |
| Entire field | 350–2500 nm | 2.876 | 2.313 | −0.160 | 0.775 |

### When each field was new

The wider spectrum reduced pooled error on new fields. Even so, its RMSE rose 47.8% compared with its result on familiar fields. On F the wider input slightly increased error. A small pooled bias hides opposite mistakes on B and C.

| Field | Rows | Points | Mean RMSE | Visible RMSE | Visible bias | Visible R² | Full RMSE | Full bias | Full R² |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| A | 70 | 35 | 3.678 | 3.314 | −0.109 | 0.188 | 3.184 | −0.805 | 0.250 |
| B | 70 | 31 | 6.189 | 3.064 | +2.493 | 0.474 | 2.356 | +1.798 | 0.689 |
| C | 70 | 32 | 8.342 | 3.932 | −2.973 | −0.551 | 3.400 | −2.129 | −0.160 |
| D | 70 | 33 | 5.305 | 3.540 | +1.897 | 0.466 | 2.411 | +1.307 | 0.753 |
| E | 53 | 27 | 8.909 | 3.278 | −0.292 | −0.280 | 2.864 | −1.315 | 0.023 |
| F | 53 | 30 | 7.683 | 2.849 | −1.177 | −0.094 | 2.895 | −0.074 | −0.130 |

[All field scores, including MAE and fold settings](summary.json) are sample-weighted. R² equals one minus squared prediction error divided by the sum of squared deviations from the evaluation subset's own mean. A negative field R² means that field’s mean, known only in hindsight, would fit it better. The deployable comparison uses only the training-set mean.

## Method and limits

* [The study](https://soil.copernicus.org/articles/10/231/2024/) selected 386 laboratory reference samples from a larger pool across six fields in eastern Switzerland. Each `spc_mean` is an average of five replicates. These are selected samples from one region. The effective number of whole-field tests is six.
* Both splits fit one pooled model per fold. Six location folds balance sample counts within each field. All depths and dates for a given `Field` and `Point` stay together. The second split holds out A through F in turn. Training sizes are 321–322 versus 316–333 rows. The paper used point-and-date grouping and partial least squares regression. Here we group across dates and fit ridge regression.
* Only reflectance values enter the regression. Identifiers determine splits. Other laboratory quantities supply no predictors. Each training fold centers its own spectra and target. Ridge shrinkage is a multiple of the sum of squares of those centered spectra. Five grouped inner folds on training locations select among powers of ten from 1 through 10⁻⁸ by total squared error. The smallest penalty won 23 of 24 times, so this grid does not establish optimal shrinkage.
* The field split tests geographic transfer under the same laboratory setup. Spectral coverage, field conditions, moisture and instrument response could change the result. These errors cannot validate absorbance, fluorescence, composition identification or field operation.

## Reproduce

Use Python 3.11 in a separate environment. Download `Zenodo_upload.zip` from [Zenodo version 1.0](https://doi.org/10.5281/zenodo.10691695) outside this checkout. Run from the repository root.

```sh
study=tools/science_review/soil_study
python -m pip install -r "$study/requirements.txt"
export OPENBLAS_NUM_THREADS=1 VECLIB_MAXIMUM_THREADS=1
python -B "$study/transfer.py" /path/to/Zenodo_upload.zip --check
python -B -m pytest -p no:cacheprovider -q "$study/test_transfer.py"
```

Omit `--check` to print the aggregate JSON. The reader checks the release digest, parses only `Metadata.csv` and `Spcdata`, and checks each wavelength vector and column name. It never runs the included R scripts. The archive contains nested tables, so parsing can take a minute and substantially more memory than its compressed size. No raw observations or per-sample predictions are redistributed. Tests use tiny synthetic fixtures and the aggregate summary.

**Credit.** Simon Oberholzer, with Laura Summerauer (2024), [dataset and R codes for the Swiss field study](https://doi.org/10.5281/zenodo.10691695), version 1.0, [CC BY 4.0](https://creativecommons.org/licenses/by/4.0/). This analysis changes the validation groups and modeling method and reports newly computed aggregate scores. The [paper](https://doi.org/10.5194/soil-10-231-2024) is by Simon Oberholzer, Laura Summerauer, Markus Steffens and Chinwe Ifejika Speranza.
