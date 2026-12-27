# An absorbance library with known ingredients

**A simple additive fit was the best first choice.** On 30 unseen combinations its mean absolute concentration error was 1.67% of each component's individual scale. A component could still be missed by 20.55% of that scale. The data contain four known inorganic components on one teaching instrument. They provide no estimate of performance on soil, dissolved carbon, fluorescence, unknown organics or CU hardware.

## What was actually measured

David Harvey, [Spectral Data Set with Suggested Uses](https://chem.libretexts.org/Ancillary_Materials/Worksheets/Worksheets%3A_Analytical_Chemistry_II/Spectral_Data_Set_with_Suggested_Uses), ASDL via Chemistry LibreTexts, PITTCON 2018. The page lists [CC BY-NC-SA 4.0](https://creativecommons.org/licenses/by-nc-sa/4.0/). Keep that attribution, source and license with the adapted educational examples. They contain transposed and sliced observations, scaled labels, fitted coefficients, derived challenge scores and comparisons under synthetic perturbations. They are distributed separately from the software.

The [revision 1 workbook](https://chem.libretexts.org/@api/deki/files/354239/Activity_Harvey_Spectral_Data_Set.xlsx?revision=1) has 80 records, recorded with a Vernier SpectroVis Plus. The source page describes 642 wavelengths. The `allSpec` sheet actually has **642 total columns**, seven metadata fields and 635 wavelength columns (H–XR). We use the measured 380.5–899.5 nm range, including all 683 negative observations. Worksheet row numbers include the header. No blank subtraction, interpolation or smoothing is applied to the recorded test data.

## Design and scores

The [protocol](PROTOCOL.md) fixes the evaluation. We held out each of six two-component groups among the 50 development rows, retaining the 20 single standards. This compared 38 configurations per window. We refit each method's development winner and tested 24 three-component and six four-component rows. Every component already appears in development. No independent acquisition campaign or second instrument is represented.

Each prediction is scaled by the highest individual standard for that component. The denominators, in Cu, Co, Cr, Ni order, are 50.0, 100, 37.5 and 130 mmol/L. Average absolute errors give equal weight to each of the 120 scaled outputs. The percentages do not describe mass fractions or relative error at a particular concentration. Absolute-error tables do not imply a percentage accuracy.

| Full measured range | Development error | Test error | Drift error | +4 nm error | Exact sets at 5% |
|---|---:|---:|---:|---:|---:|
| Additive fit to individual standards | 4.868% | 1.670% | 1.857% | 2.279% | 30/30 |
| Learned forward model with offset | 5.216% | 2.222% | 2.076% | 2.482% | 28/30 |
| Partial least squares | 5.814% | 4.078% | 4.087% | 4.070% | 22/30 |
| Ridge regression | 6.088% | 2.244% | 2.255% | 2.806% | 30/30 |
| Nearest spectrum, scaled | 13.676% | 8.824% | 8.827% | 8.770% | 0/30 |

The last baseline can only return a component combination seen during development, at most two ingredients. It cannot recover an exact three- or four-component set. All methods see the same held-out observations. Drift and shift reuse those observations and only illustrate sensitivity. The separate visible window has 450 channels at 420.1–780 nm. Its winning additive model removes a fitted straight baseline and scores 2.014% test error. [All results](metrics.json) include different thresholds and component counts.

### How the apparent success breaks down

* A component is called present at or above a chosen share of its own scale. The additive model recovers 29/30, 30/30 and 15/30 complete sets using illustrative cutoffs of 2.5%, 5% and 10%. These cutoffs do not establish detection limits. On row 31 the Cu estimate was 7.45% versus an actual 28% of its scale. Calling it present at 5% hides the concentration error.
* We omitted each reference separately and fit the remaining three. A reconstruction mismatch flagged 62 of 72 cases that needed the missing ingredient. It missed 10, all at the weakest tested positive level. It flagged zero of the 24 matched cases where the omitted ingredient was absent. These 96 checks reuse 24 spectra. The mismatch rule uses the 95th percentile on known development data, including its own training standards. It cannot identify the missing ingredient. This is a limited diagnostic, with no calibrated probability of being correct.
* **Anomaly retained.** On rows 72–76 and 77–81, the direction of spectral change as the labeled amount increased opposed the difference between the two pure standards. The cosines are about −0.961 and −0.999. The four other groups exceed +0.995. These two series contribute 86.14% of the additive model's full-range development absolute error. The cause is unknown. An exploratory exclusion of both groups from training and validation makes eight-component PLS the development winner (0.509% versus 1.012% for the additive fit). We retain the original rows and conclusions with this limitation. We do not report a new challenge score after this inspection.

## Reproduce locally

Use a clean Python 3.11 environment with NumPy 1.26.4, openpyxl 3.1.5 and pytest 8.4.2. Keep the downloaded workbook and derived examples outside source control. From the repository root, set `ROVER_HARVEY_WORKBOOK` to the original workbook path and `OUT` to a new output directory. Use a new filename for each experiment.

```sh
export ROVER_HARVEY_WORKBOOK OPENBLAS_NUM_THREADS=1 VECLIB_MAXIMUM_THREADS=1
export ROVER_HARVEY_EXAMPLES="$OUT/absorbance.json"
study=tools/science_review/absorbance_study
python -B "$study/study.py" "$ROVER_HARVEY_WORKBOOK" --report "$OUT/metrics.json" --examples "$ROVER_HARVEY_EXAMPLES"
python -B "$study/audit.py" "$ROVER_HARVEY_WORKBOOK"
python -B -m pytest -q -p no:cacheprovider "$study"
node --test tools/science_review/tests/estimates.test.cjs
```

The application discards the Python prediction arrays during assembly and evaluates the fitted coefficients in JavaScript. The optional browser-math tests compare every output against the independent Python implementation (3,600 scalar values across both ranges and three signal conditions), plus all 192 missing-reference trials. The workbook checksum and development-only export guard prevent training on an unexpected release or challenge composition.
