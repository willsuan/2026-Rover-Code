# Grouped mineral reflectance benchmark

**Goal.** Test whether supervised learning improves nearest-reference matching on a small, measured mineral library. The primary input is a reflectance curve from 420 to 780 nm. The benchmark does not evaluate absorbance, instrument counts, local samples or any rover sensor.

## Sampling plan

Use only measured `splib07a` entries in the Minerals chapter of the [USGS Spectral Library Version 7 Data](https://www.usgs.gov/data/usgs-spectral-library-version-7-data) with absolute reflectance flag `AREF` and spectral grades a or b. Use the Beckman spectrometer for the main exercise. The public archive contains several grain-size fractions of the same specimens. Choose the first eligible filename in ASCII order per identifier and instrument family. Derive identifiers from the token following the label, stripping dot suffixes. Treat MPCMA2-B and MPCMA2-C as one group and merge GDS113a and GDS116a with GDS113 and GDS116. These are catalog groups, without a guarantee of independent mineral origins. The specimen check and wavelength coverage were inspected before this design.

- **Known labels.** Actinolite, Almandine, Alunite, Hematite, Jarosite, Kaolinite, Montmorillonite, Muscovite and Olivine. There are 69 Beckman groups, at least five per label.
- **Outside the library.** Andradite, Grossular, Halloysite, Illite, Lepidolite, Phlogopite, Quartz, Spessartine, Talc, Goethite, Antigorite and Gypsum. All 41 Beckman groups stay out of fitting and threshold calibration.
- **Artificial pairs.** Use every unordered pair of available Beckman test groups from different known classes within one fold. Average their reflectances equally before extracting features. This linear blend tests ambiguous input. It does not measure the behavior of a physical mineral mixture.
- **Different instrument.** Test additional ASD-family representatives on the same folds. Hold every matching specimen ID out of the Beckman references, regardless of instrument or grain size. Keep this small diagnostic separate. It reuses some of the same materials.

Assign five folds separately within each Beckman class by a fixed SHA-256 ordering of specimen identifiers, round robin with a deterministic class offset. Put each ASD-only ID into a fold by its own hash. Each group receives one test fold. The same train and test groups apply across methods. Never use an unknown mineral, blend, ASD spectrum or outer test specimen to select a model, tune a parameter or calculate a rejection threshold.

## Fixed comparisons

Interpolate at 5 nm intervals separately within three experiments. Use 420–780 nm for the primary case. Add 880–1000 nm in the second case. For a broader reference comparison use 420–780, 880–1320, 1500–1800 and 2000–2400 nm. Endpoints are inclusive. These are diagnostic windows without an assumed instrument response. Ignore deleted-channel sentinels. Do not extrapolate or bridge missing spans over 30 nm. Report unmeasurable cases explicitly.

1. **Angle.** Assign the nearest reference by spectral angle. Use Euclidean chord distance between unit vectors for ranking and report the angle in degrees.
2. **Shape.** Use nearest Euclidean distance on three concatenated features. Include the unit spectrum, mean-relative deviations, and local contrast against the mean of points 20 nm to either side within each contiguous segment. Normalize the last two blocks by root sum of squares with respective RMS floors of 0.05 and 0.01 added in quadrature. This dampens vanishing contrast on nearly flat spectra.
3. **Ridge.** Learn one linear score per mineral on the same shape features by balanced ridge least squares. Give each class equal total weight, with sample weights averaging one. Use one-hot targets centered by the uniform class mean, penalty 0.1 and the highest score as the candidate. Do not interpret the scores as probabilities.

For each method compute a refusal score equal to the squared distance to the closest training example of the predicted class divided by the closest distance to a different class, floored in the denominator at 1e-12. Use chord distances for Angle and feature distances for Shape and Ridge. Set a separate threshold per method and fold to the 80th percentile by nearest rank on **leave-one-group-out predictions inside training**. Accept scores at or below this threshold. It is a heuristic with no guarantee for new materials.

## Reading the results

The primary comparison is balanced accuracy on available known Beckman groups **before refusal**. Compare Ridge to both nearest controls to distinguish learning from a change of representation. Also count correct candidates, accepted predictions, accepted errors, outside-label false acceptances, and accepted artificial blends. Record paired regressions, per-class outcomes and fold variation. Accuracy among accepted examples depends on coverage. A material outside a short list has no correct forced label. Rejecting synthetic pairs is a conservative stress objective. Pairs reuse their parents, and folds share training examples. These counts do not estimate independent field-trial rates.

Keep failed results, report all three windows and avoid changes based on outer-fold outcomes. Publish only code, tests and aggregate measurements. A separate optional local replay can show held-out examples and strictly training-only neighbors.
