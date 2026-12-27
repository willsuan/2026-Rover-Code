# Does the stream model transfer to coastal water?

**The simple 254 nm line had the smallest pooled error.** Removing the intercept from two-component partial least squares (PLS) cut its RMSE by only 2.4%, versus 62% in the exploratory [2025 stream comparison](../stream_followup/README.md). The change still produced one impossible estimate, so it failed the [predeclared external test](PROTOCOL.md). None of these regressions should automatically report concentrations on the rover.

## An independent archive with a different range

We trained once on all 72 Harvard Forest HF459 observations through 2024. No 2025 rows or coastal observations contributed to any fit, wavelength choices or calibration. The 451 inputs are published absorption coefficients at each integer wavelength from 250 through 700 nm. The target is independent laboratory dissolved organic carbon (DOC) in mg C/L. The line has an intercept. Both PLS fits use the full spectrum. We preserved negative inputs and estimates.

[BCO-DMO dataset 3296](https://www.bco-dmo.org/dataset/3296) contains 122,745 wavelength rows. Each campaign and station key identifies one spectrum with consistent metadata and one row per nm from 250 through 750. Of 245 unique spectra, 11 lack a DOC value (10 of 47 Atchafalaya and one of 198 Mississippi Plume). We scored every remaining pair. All 234 paired spectra predate the training data. The comparison tests geographic and measurement transfer retrospectively. Only 11 collection dates contribute, and nearby samples can be correlated.

- **Units.** The [publisher’s methods, p. 3](https://www.bco-dmo.org/dataset/3296/Dataset_description.pdf#page=3) give a 0.1 m optical path and the factor 2.303 for converting blank-corrected absorbance into Napierian absorption per meter. The released `a_lambda` already has those units. We used it directly. We converted only the separate DOC reference from µmol C/L to mg C/L by multiplying by 0.012011. No DOC-derived quantity enters the optical features.
- **Processing.** The publisher identifies both collections as processed and describes an exponential fit in Equation 2. Every one of the 245 released 250–700 nm series has both a rise and a fall exceeding 0.001 m⁻¹ between adjacent wavelengths. Also, 167 contain negative coefficients. A single exponential with a fixed slope cannot explain those direction changes. The [diagnostic](archive.py) cannot rule out smoothing or other processing. These are published coefficients with uncertain processing history. The [deployment details](https://www.bco-dmo.org/dataset/3296/Dataset_description.pdf#page=8) and instruments differ, so this test cannot isolate any one cause of error.
- **Extrapolation.** At 254 nm the training range was 10.47–601.75 m⁻¹ and the paired coastal range was 0.90–36.26 m⁻¹. Of 234 pairs, 199 were below the training minimum at this band and 129 below the training minimum in DOC. We retained them all.

## Scores

Each pair counts once. Errors are in mg C/L. Bias is estimate minus laboratory value. Worst is the largest absolute error. The last two columns are per-campaign RMSE.

| Model | RMSE | MAE | Bias | Worst | Negative / 234 | Atchafalaya 2007 (37) | Mississippi Plume 2000 (197) |
|---|---:|---:|---:|---:|---:|---:|---:|
| Training mean | 12.456 | 12.418 | 12.418 | 13.650 | 0 | 11.999 | 12.540 |
| 254 nm line | 0.671 | 0.517 | −0.486 | 2.508 | 0 | 0.741 | 0.658 |
| Centered PLS | 0.807 | 0.741 | −0.718 | 2.465 | 3 | 0.659 | 0.832 |
| Zero-intercept PLS | 0.788 | 0.720 | −0.699 | 2.458 | 1 | 0.644 | 0.812 |

The full spectrum helped on Atchafalaya. The 254 nm line won overall even with equal weight on each campaign (RMSE 0.701, versus 0.733 for zero-intercept PLS and 0.750 for centered PLS). Leaving one date out of scoring at a time kept the two PLS fits only 0.018–0.020 mg C/L apart. In the 171 observations with salinity at least 30, every model did worse than that subgroup's observed mean (negative R²). This mean is a retrospective reference only. Dates and salinity never enter the regression.

For Mississippi Plume `sample-090` on 23 June 2000, the measured DOC was 0.715 mg C/L. The line gave 0.722, centered PLS −0.130 and zero-intercept PLS −0.085. The [full report](summary.json) includes each group’s ranges, R² and worst case. These data cannot compare humans with ML or demonstrate accuracy on CU hardware.

## Source credit and reuse

- Chris Osburn, Thomas Bianchi, Robert F. Chen, Paula Coble, Eurico D’Sa, George B. Gardner and Xu-Chen Wang. [Gulf of Mexico absorption spectra and DOC, GoMX NACP-OCB, BCO-DMO 3296](https://www.bco-dmo.org/dataset/3296), final version 21 June 2011. [CC BY 4.0](https://creativecommons.org/licenses/by/4.0/) permits including the unchanged [CDOM.csv](https://datadocs.bco-dmo.org/dataset/3296/file/6YYMwQkhPYVV2r/CDOM.csv) in an offline copy. Keep this attribution, source and license with the file and preserve recipients’ reuse rights. The pairing, band selection, conversion to mg C/L, predictions and summaries are our own analysis. No endorsement is implied.
- C. Fichot, A. Whittington, J. Hong, K. Kaiser and N. Ghosh (2026), [Harvard Forest HF459 v1](https://doi.org/10.6073/pasta/8c70d34ad58a58021dea56acf49e8523), Environmental Data Initiative, [CC0 1.0](https://creativecommons.org/publicdomain/zero/1.0/).

## Inspect an individual result

Build the [science app](../README.md) with both `--streams` and `--coastal`. The same parser verifies the unchanged coastal source, selects 451 channels and excludes the eleven missing lab results. The browser gets the published curves and reference values. It refits the two PLS variants and the line on 72 earlier Harvard Forest records. Coastal predictions receive spectra alone. No coastal label is used to adjust the fit. The browser checks each survey and the combined errors and negative counts. The [independent check](test_browser.py) compares all 702 predictions and tests that changing the 2025 forest measurements cannot change the results.

The **Coastal test** opens on a deliberately selected failure, `sample-090` from 23 June 2000. The published value converts to 0.715 mg C/L. The line gives 0.722 while original PLS gives −0.130 and the zero-intercept version gives −0.085. Both negatives remain in the reported errors. Use **Largest miss** on the combined data to see `GOM18S`. Its lab result was 3.797 mg C/L, and all three methods missed by over 2.45 mg C/L. These examples demonstrate failure modes. Use all observations for a performance comparison.

## Reproduce

Follow the [HF459 download and environment instructions](../stream_study/README.md#reproduce). Set `ROVER_STREAM_SOURCES` to that folder, `ROVER_COASTAL_CSV` to the unchanged 13,367,663-byte CSV linked above and `OUT` to an empty directory. The [reader](archive.py) pins its SHA-256. Run from the repository root.

```sh
export ROVER_STREAM_SOURCES ROVER_COASTAL_CSV OPENBLAS_NUM_THREADS=1 VECLIB_MAXIMUM_THREADS=1 OMP_NUM_THREADS=1
python -B -W error -m tools.science_review.stream_external.study \
  "$ROVER_STREAM_SOURCES" "$ROVER_COASTAL_CSV" --check --predictions "$OUT/external-predictions.csv"
python -B -W error -m pytest -q -p no:cacheprovider tools/science_review/stream_external
```

Omit `--predictions` and its file to verify without writing. Tests independently calculate the optical fits and check that changing coastal labels, salinity and excluded 2025 training records cannot change any prediction.

### Why NEON was excluded

The [NEON water chemistry guide, printed p. 12](https://data.neonscience.org/api/v0/documents/NEON_waterChem_userGuide_vH1#page=16) gives a 220–600 nm range. That leaves 100 required bands absent. The [NEON software](https://github.com/NEONScience/NEON-absorbance) calculates derived metrics, and the [associated release](https://zenodo.org/records/20039155) supplies summary tables. Neither supplies the missing full grid. We did not reconstruct channels from DOC-normalized values, shorten the fitted grid or fill in the missing wavelengths.
