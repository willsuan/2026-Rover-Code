# Comparing nonnegative optical estimates

These choices were written before fitting the follow-up models. We had already seen the [original HF459 comparison](../stream_study/README.md), including the negative predictions and the exploratory window that began at 300 nm. No observation in this release is a new independent validation of this design. This is a local analysis plan for a retrospective experiment.

## Fixed comparisons

Use the same 96 spectrometer records, 451 signed absorption coefficients in m⁻¹ and separate lab observations of dissolved organic carbon in mg/L. Keep the original campaign matching, control files and three splits. Also fit only the other brook in 2023 to forecast 2024. This earlier time split tests a different direction of seasonal transfer using the same archive. Arthur stations remain together.

The primary candidate is a positive two-band **shape model**. Let A be the coefficient at 254 nm and B the coefficient at 365 nm, the two channels of the earlier two-band baseline. Fit log(DOC/A) against log(B/A) with an intercept. Use Huber residuals in log units with fixed transition 0.10 and ridge penalty 0.01 per training row on the slope only. Use 30 reweighted least squares steps starting with equal weights. Multiply A by the exponentiated fit. The linear scaling with absorption at fixed spectral shape is an assumption.

Include these comparisons without selecting parameters from test labels.

- The original two-component 250–700 nm partial least squares (PLS), the same estimates floored at zero and their unaltered error and correction counts.
- A 254 nm line with a nonnegative intercept and slope fitted by least squares.
- Two simple 254 nm fits through the origin. Use least squares and the median lab-to-optical ratio.
- The same robust shape model with three log ratios using 300, 365 and 420 nm, each divided by A.
- A median of three proportional fits, one each at 254, 300 and 365 nm. Use the respective training median ratios.
- A hybrid that uses the original PLS within the training range of A and the two-band shape model outside it. Floor impossible in-range PLS values at zero and count corrections.

Only the proportional and shape calculations require positive selected bands and lab targets. Reject an invalid study input explicitly. Never clip measured coefficients, shift labels, use carbon-normalized inputs or withhold difficult cases from the overall results. All scale factors, spectral statistics and ranges use training records only. No dates or locations enter the model.

## Decision and diagnostics

Compare the two-band shape model against zero-floored PLS on 2025 measurements of an unseen brook, with the other brook contributing 2023–24 training data. Call it an improvement in this test only if pooled and both brook RMSE decrease, pooled MAE and worst error do not rise, and there are zero negative predictions. Call improvement consistent only if these requirements also hold in the earlier 2024 transfer and all-dates transfer tests. A failed comparison stays in the report.

Report pooled, brook and station errors, signed bias, worst error, number of negative estimates, magnitude extremes, and behavior below, within and above each training fold's optical range. Lab values below 5 mg/L are a descriptive subgroup, never a routing rule. Report the effect of excluding each date from the pooled scoring once, retaining the original fits. These are sensitivity checks, not independent confidence limits. Time the two primary folds locally, with the source arrays already loaded. No model or trained weights move to the rover.
