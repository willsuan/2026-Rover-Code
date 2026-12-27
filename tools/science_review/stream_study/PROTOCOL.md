# Can more wavelengths help with a new stream?

Lock these choices after inspecting headers, dates, lab IDs, the first lab values and file completeness, before fitting any model or scoring any predictions. This is a retrospective exploratory analysis. There is no external registration.

Use [HF459 v1](https://doi.org/10.6073/pasta/8c70d34ad58a58021dea56acf49e8523) files 07, 08, 11, 12, 14 and 15. Match Fichot lab DOC to the spectrum at the same station on the same date. The other lab took DOC-only samples, sometimes on the same date. Fail if there is no unique matching Fichot result. Use the 250–700 nm documented range. Do not include 701–800 nm, SUVA, dates, locations, labels or water chemistry in model features. Preserve negative coefficients. Express dissolved carbon in mg/L using 0.012011 mg per µmol of carbon.

**Primary.** For each of two brooks, fit on the other brook through 2024 and test on this brook's 2025 records. Exclude the other dates and locations. Group the upper and lower stations of Arthur Brook together. Primary comparison is a fixed full-spectrum ridge model versus the 254 nm line on pooled RMSE. Prefer the extra channels only if both brook errors and pooled error decrease. Check bias, mean absolute error, largest miss and whether each model beats the training mean.

**Secondary.** Compare the same 2025 test data with both brooks available through 2024. Also leave one entire brook out with all dates available at the other brook. These are related tests on the same measurements. Report results by brook. Two nearby streams do not characterize a population of sites.

Fit on each training fold only, without tuning, trimming, clipping or dropping large errors. Compare the training mean, straight lines with intercept on coefficients at 254 and 420 nm, a two-band line with 254 and 365 nm, the fixed unit-penalty ridge in the offline evaluation tool with and without UV (420–700 nm for the visible comparison), two-component mean-centered partial least squares and Gaussian kernel ridge. For the Gaussian kernel use the existing centered kernel implementation with training median nonzero squared distance, multiplier 1 and penalty 0.001 times the centered kernel trace. The last two use 250–700 nm. None of the fitted models will score rover data.

Keep the results separate from the Finnish single-band study. The public stream files report Napierian absorption coefficients per meter. Neither raw optical density nor a number printed with different units is interchangeable with this measurement.
