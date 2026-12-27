# Which wavelengths help estimate dissolved organic carbon?

**Our main hypothesis failed.** The full 250–700 nm ridge fit lost to a straight line on 254 nm when both the brook and year changed. Of eight planned models, two-component partial least squares (PLS) had the lowest pooled root mean squared error (RMSE), 1.58 mg/L. Its predictions were negative on three of 24 tests. These are useful estimates to compare offline. Automatic reporting remains off.

## What the public data contain

Fichot C, Whittington A, Hong J, Kaiser K and Ghosh N (2026), [Stream Sampling for Dissolved Organic Matter in Arthur and Nelson Brooks at Harvard Forest 2023–2025](https://doi.org/10.6073/pasta/8c70d34ad58a58021dea56acf49e8523), HF459 v1, Environmental Data Initiative, [CC0 1.0](https://creativecommons.org/publicdomain/zero/1.0/). See the [archive metadata](https://harvardforest1.fas.harvard.edu/exist/apps/datasets/showData.html?id=HF459). The models, paired exports, scores and plots are our reanalysis.

* There are 32 dates per station, two Arthur stations and one Nelson station, for 96 different optical records. A station and date always match one Fichot lab result. On two dates another team reported a separate carbon-only result at each station. We use only the paired campaign. The archive uses dates for optical records and supplies no common individual vial ID.
* The optical measurement is a Napierian absorption coefficient in m⁻¹, measured on a PerkinElmer Lambda 650. The independent lab result is dissolved organic carbon (DOC), converted from µmol/L to mg/L using 0.012011. No specific UV absorbance (SUVA) feature is allowed because its calculation uses DOC. The models never see the test values, station IDs or collection dates as optical inputs.
* Files list bands through 800 nm while the methods describe 250–700 nm. We keep the documented 451 bands including 55 negative coefficients. There are 43,296 measured values in this study. They stay separate from the absorbance and reflectance library. The measurement has different units from raw absorbance in OD.
* The [original comparison](PROTOCOL.md) specifies eight fixed models. Centering, wavelength scales, directions and kernel sizes use training observations only. Two PLS components mean two directions in optical data. They have no direct interpretation as two chemical constituents.

## A new brook in 2025

For 16 Arthur records, fit on 24 earlier Nelson observations. For eight Nelson records, fit on 48 earlier Arthur observations. Every held-out reading is from 2025 and every training reading is earlier. Pooled scores weight each observation equally. MAE is mean absolute error. Bias is estimate minus lab. All errors are in mg/L. Negative predictions count in every metric.

| Model | RMSE | MAE | Bias | Worst miss | Arthur RMSE | Nelson RMSE | Negative / 24 |
|---|---:|---:|---:|---:|---:|---:|---:|
| Training mean | 24.17 | 23.01 | 11.68 | 32.78 | 26.40 | 18.93 | 0 |
| 254 nm line | 2.04 | 1.85 | -0.86 | 3.72 | 2.38 | 1.08 | 3 |
| 420 nm line | 2.95 | 2.54 | -0.83 | 6.89 | 3.34 | 1.95 | 6 |
| 254 + 365 nm | 1.97 | 1.76 | -1.48 | 3.50 | 2.14 | 1.59 | 3 |
| Ridge 420–700 | 4.49 | 2.24 | 1.31 | 16.47 | 5.30 | 2.05 | 0 |
| Ridge 250–700 | 3.09 | 1.44 | 0.77 | 11.29 | 3.65 | 1.41 | 0 |
| PLS 250–700 | 1.58 | 1.37 | -1.17 | 2.09 | 1.87 | 0.70 | 3 |
| Gaussian kernel | 17.57 | 15.44 | 7.10 | 30.45 | 18.23 | 16.15 | 0 |

The sign of the primary comparison depends on the loss. Full ridge had lower MAE than the 254 nm line, but a large error on July 16 raised its RMSE. It predicted 28.75 mg/L at Lower Arthur against a measured 17.46. PLS improved RMSE on each brook relative to the line. Gaussian kernel ridge had severe failures. The sites have different concentration ranges. A model that cannot extrapolate can fail when moving to a new stream.

## Exploratory removal of the ultraviolet end

We added the four shorter windows **after reviewing the original fits**. Each starts at the indicated lower wavelength. The upper end stays fixed. Entries are PLS RMSE in mg/L. Column two repeats the main test. Column three trains on both brooks through 2024 and tests at both brooks in 2025. The last RMSE column withholds each brook with all dates available at the other. The splits reuse measurements and are unsuitable as independent replications.

| Band range, nm | New brook in 2025, 24 | Known brooks in 2025, 24 | New brook all years, 96 | Negative in primary / 24 |
|---|---:|---:|---:|---:|
| 250–700 | 1.58 | 0.51 | 1.98 | 3 |
| 280–700 | 1.28 | 0.47 | 1.77 | 2 |
| 300–700 | 1.02 | 0.52 | 1.88 | 0 |
| 350–700 | 1.98 | 1.04 | 2.60 | 0 |
| 420–700 | 4.08 | 1.67 | 3.83 | 9 |

For the July 2, 2025 Nelson reading, the lab value was 34.10 mg/L. The original PLS fit gave 32.41 and using only 420–700 nm gave 41.62. This example was picked for its visible-range failure. The 300–700 nm result is a lead for another dataset. Picking this range from the observed outcomes would invalidate a fresh-test claim. A wavelength cutoff alone does not simulate a new instrument.

Only two nearby brooks and eight test dates per station contribute to the main test. No transfer to soil, a different spectrometer or a rover follows from these data. The [optional team evaluation](../calibration/README.md) compares the same PLS family on suitable user measurements using an independent split policy. It never loads these public fitted values.

## Reproduce

Download these six unmodified CSVs from the archive to a directory outside the checkout. Byte-level hashes in [study.py](study.py) pin version 1.

- [hf459-07-al-doc-w.csv](https://harvardforest.fas.harvard.edu/data/p45/hf459/hf459-07-al-doc-w.csv)
- [hf459-08-al-cdom-w.csv](https://harvardforest.fas.harvard.edu/data/p45/hf459/hf459-08-al-cdom-w.csv)
- [hf459-11-au-doc-w.csv](https://harvardforest.fas.harvard.edu/data/p45/hf459/hf459-11-au-doc-w.csv)
- [hf459-12-au-cdom-w.csv](https://harvardforest.fas.harvard.edu/data/p45/hf459/hf459-12-au-cdom-w.csv)
- [hf459-14-nb-doc-w.csv](https://harvardforest.fas.harvard.edu/data/p45/hf459/hf459-14-nb-doc-w.csv)
- [hf459-15-nb-cdom-w.csv](https://harvardforest.fas.harvard.edu/data/p45/hf459/hf459-15-nb-cdom-w.csv)

Use Python 3.11, NumPy 1.26.4, pytest 8.4.2 and Node 22 or newer. Set `ROVER_STREAM_SOURCES` to that directory and `OUT` to an empty local directory. From the repository root run

```sh
export ROVER_STREAM_SOURCES OPENBLAS_NUM_THREADS=1 VECLIB_MAXIMUM_THREADS=1 OMP_NUM_THREADS=1
export ROVER_STREAM_EXAMPLES="$OUT/streams.json"
export ROVER_STREAM_PREDICTIONS="$OUT/stream-predictions.csv"
python -B -m tools.science_review.stream_study.study "$ROVER_STREAM_SOURCES" --check \
  --examples "$ROVER_STREAM_EXAMPLES" --predictions "$ROVER_STREAM_PREDICTIONS"
python -B -W error -m pytest -q -p no:cacheprovider tools/science_review/stream_study
node --test tools/science_review/tests/stream_fit.test.cjs
python -B tools/science_review/build.py --no-soil --streams "$ROVER_STREAM_EXAMPLES"
```

The study checks [all summary metrics](summary.json) to six decimal places. The browser exercises a separate PLS implementation using measured inputs only. It fits both folds locally and rejects a mismatch with the recorded score or number of impossible estimates. Tests compare all 720 individual estimates with the Python predictions. A separate least squares calculation checks all fitted two-direction predictions. The prediction CSV has 144 rows across three tests and 96 unique observations. The app accepts only the reviewed observation file. It never receives the per-row prediction CSV.
