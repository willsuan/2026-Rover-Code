# Does a single UV band predict dissolved organic carbon at a new site?

A linear fit using only lab UV absorbance at 254 nm gave a pooled error of **6.66 mg/L RMSE** for runoff across eight held-out Finnish sites. At the same sites the linear error rose to **18.46 mg/L** for porewater. A monotone fit reduced the latter to **12.70 mg/L**, with failures at individual sites. These are retrospective tests on published waters. They establish no accuracy for a rover, soil extract, visible-only spectrometer or other material.

## What the models saw

Lassi Päkkilä, Santtu Kareksela, Meseret Menberu, Masoud Irannezhad, Hannu Marttila and Anna-Kaisa Ronkanen (2026) released [Drained, restored and pristine boreal peatland porewater and runoff quality data](https://doi.org/10.5281/zenodo.23101954) under [CC BY 4.0](https://creativecommons.org/licenses/by/4.0/). This analysis selects pairs and adds predictions and scores. The [paper](https://doi.org/10.1016/j.ecoleng.2026.107953) describes the regions and separate lab measurements on [pp. 2–3](https://helda.helsinki.fi/server/api/core/bitstreams/96a9af50-7785-4472-a164-10d4d7d2e48c/content#page=2). Specific UV absorbance (SUVA) uses the target in its denominator and would leak the answer.

- Pair `ABS_254_nm` (cm⁻¹) with dissolved organic carbon `DOC_mg_l` (mg/L) from each site and date, separately for runoff (`r_`) and porewater (`p_`). No other predictors. UV254 is a single published optical value. Raw spectral traces and individual detection-limit flags are unavailable. The authors describe half-limit substitutions in their analysis. We use the worksheet as supplied.
- Each series starts with 717 unique site/date rows. Runoff excludes 44 with both values missing, seven missing UV and one zero UV. Porewater excludes 390 with both missing, two missing UV and six zero UV. Zero readings are ambiguous. Six of the seven cluster on 4 May 2020, including a self-referencing formula in cell AH161. The reader uses cached spreadsheet values only. It retains positive extremes and performs no imputation.
- The landing page describes 2008–2020. The workbook extends through 2022. All 33 runoff and 13 porewater pairs after 2020 count in the benchmark.

## Grouped tests

Refit on the other seven sites or the other region, withholding every date for the test group. Central Finland contains S3, SC3, F1, F2, FC1 and F11/1. Northern Finland contains F5 and FC5. Compare a training mean, ordinary least squares with an intercept and isotonic least squares with tied values weighted by count. The latter interpolates between fitted levels and holds endpoints beyond the training span. The line extrapolates. No test-fold tuning or outlier trimming.

| Water | Held out | Pairs | Mean RMSE | Linear RMSE | Isotonic RMSE | Linear R² | Isotonic R² | UV outside training span |
|---|---|---:|---:|---:|---:|---:|---:|---:|
| Runoff | Site | 665 | 19.49 | 6.66 | 6.67 | 0.869 | 0.868 | 1 |
| Runoff | Region | 665 | 25.77 | 7.05 | 12.29 | 0.853 | 0.554 | 168 |
| Porewater | Site | 319 | 28.08 | 18.46 | 12.70 | 0.508 | 0.767 | 8 |
| Porewater | Region | 319 | 36.73 | 18.25 | 17.26 | 0.519 | 0.570 | 70 |

Errors are in mg/L and pooled by observation. [Saved scores](summary.json) include per-group RMSE, MAE, signed bias (prediction minus reference), maximum absolute error and R² against the observed mean of each scored set. Repeated dates, nearby catchments and only two uneven regions limit inference. Site holdout allows neighbors in training. Neither split tests future seasons independently.

At S3, UV254 of 14.59 cm⁻¹ led the site-held linear fit to predict 336.89 mg/L against 108 observed. Isotonic regression also failed at SC3 (porewater R² −0.957). On region-held porewater, isotonic had lower RMSE but higher MAE than linear (10.06 vs 9.00 mg/L). A plot should show the water type, training span and individual errors alongside any pooled score.

### Exploratory range check

The viewer also asks what would happen if estimates were withheld for UV readings below the training minimum or above the training maximum. Each fold uses only the other groups’ UV readings to set that range. The example retains the withheld outcomes for retrospective scoring. It does not change the main study results.

With site holdouts, the rule would keep 311/319 porewater readings and withhold eight. For the linear model, RMSE was 13.29 mg/L inside the range and 81.95 outside. The largest miss among the 311 retained observations was still 99.88 mg/L. With region holdouts only 249/319 porewater readings remained within range. The training range is a warning about extrapolation, with no performance guarantee inside it.

## Reproduce

Download the two original files `Water_quality.xlsx` and `Water_quality_Metadata.txt` from the [Zenodo release](https://zenodo.org/records/23101954) into a local directory outside the repository. From the repository root with Python 3.11 in a clean environment, run

```sh
python -m pip install numpy==1.26.4 openpyxl==3.1.5 pytest==8.4.2
python -B -m pytest -q -p no:cacheprovider tools/science_review/water_study/test_water.py
python -B tools/science_review/water_study/water.py /path/to/data --check
```

The reader checks source digests and units. Omit `--check` to print scores. Add `--examples /path/to/new/examples.json` to export full-precision held-out points with attribution. An existing file is preserved. The export verifies the serialized points against all pooled and per-group scores. Keep the attribution, source, changes and license with any redistributed points.
